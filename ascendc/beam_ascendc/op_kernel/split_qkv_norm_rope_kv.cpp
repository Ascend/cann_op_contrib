// SplitQkvNormRopeKv v3：decode 专用 QKV split + Q/K RMSNorm + RoPE + K/V int8 量化写 cache。
//
// v3 优化：每 tile 处理 2 行，按行连续打包（q[2][2048]/k[2][1024]/v[2][1024]）后
// 对可批量化的向量链（Cast/Mul/Add/归约/rstd 链/Brcb/量化）合并成 2 行一次指令，
// 把每 2 行的指令数从 ~120 降到 ~84（decode 该 kernel 为指令发射受限）；
// 仅 RoPE 系数与逐 head 乘因两行 sin/cos 不同保留逐行调用。
// 数值语义与 v2 逐位一致（同一操作序列/舍入）。
#include "kernel_operator.h"
#include "split_qkv_norm_rope_kv_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t kH = 16;
constexpr int32_t kKVH = 8;
constexpr int32_t kD = 128;
constexpr int32_t kHalf = 64;
constexpr int32_t kQ = kH * kD;      // 2048
constexpr int32_t kKV = kKVH * kD;   // 1024
constexpr int32_t kTotal = kQ + 2 * kKV;  // 4096
constexpr float kEps = 1e-6f;
constexpr float kInvD = 1.0f / 128.0f;
}  // namespace

// 单行处理（tile 仅剩 1 行时）
__aicore__ inline void qkv_kv_one_row(
    const LocalTensor<bfloat16_t> &inQ, const LocalTensor<bfloat16_t> &inK,
    const LocalTensor<bfloat16_t> &inV, const LocalTensor<bfloat16_t> &sinBf,
    const LocalTensor<bfloat16_t> &cosBf, const LocalTensor<bfloat16_t> &outQ,
    const LocalTensor<bfloat16_t> &outK, const LocalTensor<int8_t> &kI8,
    const LocalTensor<int8_t> &vI8,
    const LocalTensor<float> &qf, const LocalTensor<float> &kf,
    const LocalTensor<float> &qsq, const LocalTensor<float> &ksq,
    const LocalTensor<float> &tempQ, const LocalTensor<float> &halfL,
    const LocalTensor<float> &red, const LocalTensor<float> &rstdBrcb,
    const LocalTensor<float> &vf, const LocalTensor<half> &kh, const LocalTensor<half> &vh,
    const LocalTensor<float> &qGammaF, const LocalTensor<float> &kGammaF,
    const LocalTensor<float> &sinF, const LocalTensor<float> &cosF,
    const LocalTensor<float> &coef, const LocalTensor<float> &kInvL,
    const LocalTensor<float> &vInvL)
{
    const UnaryRepeatParams upT(1, 1, 16, 16);
    const BinaryRepeatParams binT(1, 1, 1, 16, 16, 16);
    const BinaryRepeatParams bpFold(1, 1, 1, 8, 16, 16);
    const BinaryRepeatParams bpG(1, 1, 1, 16, 16, 0);
    const BinaryRepeatParams bpBrc(1, 1, 0, 16, 16, 1);
    const BinaryRepeatParams bpHead(1, 1, 1, 16, 16, 16);
    const BrcbRepeatParams brcbP(1, 8);

    LocalTensor<float> sumQ = red[0];
    LocalTensor<float> sumK = red[32];
    LocalTensor<float> sum = red[0];
    LocalTensor<float> rstd = red[64];
    LocalTensor<float> tmp = red[128];
    LocalTensor<float> blkQ = red[192];
    LocalTensor<float> blkK = red[448];
    LocalTensor<float> rstdBrcbQ = rstdBrcb[0];
    LocalTensor<float> rstdBrcbK = rstdBrcb[256];

    LocalTensor<float> qA1 = coef[0];
    LocalTensor<float> qA2 = coef[64];
    LocalTensor<float> qB1 = coef[128];
    LocalTensor<float> qB2 = coef[192];
    LocalTensor<float> kA1 = coef[256];
    LocalTensor<float> kA2 = coef[320];
    LocalTensor<float> kB1 = coef[384];
    LocalTensor<float> kB2 = coef[448];

    Cast(qf, inQ, RoundMode::CAST_NONE, kQ);
    Cast(kf, inK, RoundMode::CAST_NONE, kKV);
    Cast(sinF, sinBf, RoundMode::CAST_NONE, kD);
    Cast(cosF, cosBf, RoundMode::CAST_NONE, kD);

    Mul(qsq, qf, qf, kQ);
    Add(halfL, qsq[0], qsq[kHalf], 64, kH, bpFold);
    BlockReduceSum(blkQ, halfL, kH, 64, 1, 1, 8);
    BlockReduceSum(sumQ, blkQ, 2, 64, 1, 1, 8);

    Mul(ksq, kf, kf, kKV);
    Add(halfL, ksq[0], ksq[kHalf], 64, kKVH, bpFold);
    BlockReduceSum(blkK, halfL, kKVH, 64, 1, 1, 8);
    BlockReduceSum(sumK, blkK, 1, 64, 1, 1, 8);

    Muls(sum, sum, kInvD, 64, 1, upT);
    Adds(sum, sum, kEps, 64, 1, upT);
    Rsqrt(rstd, sum, 64, 1, upT);
    Mul(tmp, rstd, rstd, 64, 1, binT);
    Mul(tmp, tmp, sum, 64, 1, binT);
    Muls(tmp, tmp, -0.5f, 64, 1, upT);
    Adds(tmp, tmp, 1.5f, 64, 1, upT);
    Mul(rstd, rstd, tmp, 64, 1, binT);

    Brcb(rstdBrcbQ, rstd, 2, brcbP);
    Brcb(rstdBrcbK, rstd[32], 1, brcbP);
    Mul(qf[0], qf[0], rstdBrcbQ, 64, kH, bpBrc);
    Mul(qf[kHalf], qf[kHalf], rstdBrcbQ, 64, kH, bpBrc);
    Mul(kf[0], kf[0], rstdBrcbK, 64, kKVH, bpBrc);
    Mul(kf[kHalf], kf[kHalf], rstdBrcbK, 64, kKVH, bpBrc);

    Mul(qA1, qGammaF[0], cosF[0], 64, 1, binT);
    Mul(qA2, qGammaF[kHalf], cosF[kHalf], 64, 1, binT);
    Mul(qB1, qGammaF[kHalf], sinF[0], 64, 1, binT);
    Mul(qB2, qGammaF[0], sinF[kHalf], 64, 1, binT);
    Mul(kA1, kGammaF[0], cosF[0], 64, 1, binT);
    Mul(kA2, kGammaF[kHalf], cosF[kHalf], 64, 1, binT);
    Mul(kB1, kGammaF[kHalf], sinF[0], 64, 1, binT);
    Mul(kB2, kGammaF[0], sinF[kHalf], 64, 1, binT);

    Mul(qsq[0], qf[kHalf], qB1, 64, kH, bpG);
    Mul(qf[kHalf], qf[kHalf], qA2, 64, kH, bpG);
    Mul(tempQ[kHalf], qf[0], qB2, 64, kH, bpG);
    Mul(qf[0], qf[0], qA1, 64, kH, bpG);
    Sub(qf[0], qf[0], qsq[0], 64, kH, bpHead);
    Add(qf[kHalf], qf[kHalf], tempQ[kHalf], 64, kH, bpHead);

    Mul(ksq[0], kf[kHalf], kB1, 64, kKVH, bpG);
    Mul(kf[kHalf], kf[kHalf], kA2, 64, kKVH, bpG);
    Mul(qsq[kHalf], kf[0], kB2, 64, kKVH, bpG);
    Mul(kf[0], kf[0], kA1, 64, kKVH, bpG);
    Sub(kf[0], kf[0], ksq[0], 64, kKVH, bpHead);
    Add(kf[kHalf], kf[kHalf], qsq[kHalf], 64, kKVH, bpHead);

    Cast(outQ, qf, RoundMode::CAST_RINT, kQ);
    Cast(outK, kf, RoundMode::CAST_RINT, kKV);
    Cast(kf, outK, RoundMode::CAST_NONE, kKV);
    Cast(vf, inV, RoundMode::CAST_NONE, kKV);
    Mul(kf, kf, kInvL, kKV);
    Mul(vf, vf, vInvL, kKV);
    Cast(kh, kf, RoundMode::CAST_RINT, kKV);
    Cast(vh, vf, RoundMode::CAST_RINT, kKV);
    // clamp 移到 half（±127 在 half 精确；与 fp32 clamp→half 逐位一致），half 吞吐 2x
    Maxs(kh, kh, static_cast<half>(-127.0f), kKV);
    Mins(kh, kh, static_cast<half>(127.0f), kKV);
    Maxs(vh, vh, static_cast<half>(-127.0f), kKV);
    Mins(vh, vh, static_cast<half>(127.0f), kKV);
    Cast(kI8, kh, RoundMode::CAST_RINT, kKV);
    Cast(vI8, vh, RoundMode::CAST_RINT, kKV);
}

// 两行批量处理：输入/输出均为 2 行连续打包
__aicore__ inline void qkv_kv_two_rows(
    const LocalTensor<bfloat16_t> &inQ, const LocalTensor<bfloat16_t> &inK,
    const LocalTensor<bfloat16_t> &inV, const LocalTensor<bfloat16_t> &sinBf,
    const LocalTensor<bfloat16_t> &cosBf, const LocalTensor<bfloat16_t> &outQ,
    const LocalTensor<bfloat16_t> &outK, const LocalTensor<int8_t> &kI8,
    const LocalTensor<int8_t> &vI8,
    const LocalTensor<float> &qf, const LocalTensor<float> &kf,
    const LocalTensor<float> &qsq, const LocalTensor<float> &ksq,
    const LocalTensor<float> &tempQ, const LocalTensor<float> &halfL,
    const LocalTensor<float> &red, const LocalTensor<float> &rstdBrcb,
    const LocalTensor<float> &vf, const LocalTensor<half> &kh, const LocalTensor<half> &vh,
    const LocalTensor<float> &qGammaF, const LocalTensor<float> &kGammaF,
    const LocalTensor<float> &sinF, const LocalTensor<float> &cosF,
    const LocalTensor<float> &coef, const LocalTensor<float> &kInvL,
    const LocalTensor<float> &vInvL)
{
    const UnaryRepeatParams upT(1, 1, 16, 16);
    const BinaryRepeatParams binT(1, 1, 1, 16, 16, 16);
    const BinaryRepeatParams bpFold(1, 1, 1, 8, 16, 16);
    const BinaryRepeatParams bpG(1, 1, 1, 16, 16, 0);
    const BinaryRepeatParams bpBrc(1, 1, 0, 16, 16, 1);
    const BinaryRepeatParams bpHead(1, 1, 1, 16, 16, 16);
    const BrcbRepeatParams brcbP(1, 8);

    LocalTensor<float> sumQ = red[0];
    LocalTensor<float> sumK = red[32];
    LocalTensor<float> sum = red[0];
    LocalTensor<float> rstd = red[64];
    LocalTensor<float> tmp = red[128];
    LocalTensor<float> blkQ = red[192];
    LocalTensor<float> blkK = red[448];
    LocalTensor<float> rstdBrcbQ = rstdBrcb[0];
    LocalTensor<float> rstdBrcbK = rstdBrcb[256];

    Cast(qf, inQ, RoundMode::CAST_NONE, 2 * kQ);
    Cast(kf, inK, RoundMode::CAST_NONE, 2 * kKV);
    Cast(sinF, sinBf, RoundMode::CAST_NONE, 2 * kD);
    Cast(cosF, cosBf, RoundMode::CAST_NONE, 2 * kD);

    Mul(qsq, qf, qf, 2 * kQ);
    Add(halfL, qsq[0], qsq[kHalf], 64, 2 * kH, bpFold);
    BlockReduceSum(blkQ, halfL, 2 * kH, 64, 1, 1, 8);
    BlockReduceSum(sumQ, blkQ, 4, 64, 1, 1, 8);

    Mul(ksq, kf, kf, 2 * kKV);
    Add(halfL, ksq[0], ksq[kHalf], 64, 2 * kKVH, bpFold);
    BlockReduceSum(blkK, halfL, 2 * kKVH, 64, 1, 1, 8);
    BlockReduceSum(sumK, blkK, 2, 64, 1, 1, 8);

    // 64 路合并链：Q 两行 32 + K 两行 16 + pad 16（初始化为 1）
    Muls(sum, sum, kInvD, 64, 1, upT);
    Adds(sum, sum, kEps, 64, 1, upT);
    Rsqrt(rstd, sum, 64, 1, upT);
    Mul(tmp, rstd, rstd, 64, 1, binT);
    Mul(tmp, tmp, sum, 64, 1, binT);
    Muls(tmp, tmp, -0.5f, 64, 1, upT);
    Adds(tmp, tmp, 1.5f, 64, 1, upT);
    Mul(rstd, rstd, tmp, 64, 1, binT);

    Brcb(rstdBrcbQ, rstd, 4, brcbP);
    Brcb(rstdBrcbK, rstd[32], 2, brcbP);
    Mul(qf[0], qf[0], rstdBrcbQ, 64, 2 * kH, bpBrc);
    Mul(qf[kHalf], qf[kHalf], rstdBrcbQ, 64, 2 * kH, bpBrc);
    Mul(kf[0], kf[0], rstdBrcbK, 64, 2 * kKVH, bpBrc);
    Mul(kf[kHalf], kf[kHalf], rstdBrcbK, 64, 2 * kKVH, bpBrc);

    // 逐行 RoPE 系数与计算（sin/cos 两行不同）
    for (int32_t r = 0; r < 2; ++r) {
        LocalTensor<float> qfr = qf[r * kQ];
        LocalTensor<float> qsqr = qsq[r * kQ];
        LocalTensor<float> tempQr = tempQ[r * kQ];
        LocalTensor<float> kfr = kf[r * kKV];
        LocalTensor<float> ksqr = ksq[r * kKV];
        LocalTensor<float> sinFr = sinF[r * kD];
        LocalTensor<float> cosFr = cosF[r * kD];
        LocalTensor<float> cf = coef[r * 512];
        LocalTensor<float> qA1 = cf[0];
        LocalTensor<float> qA2 = cf[64];
        LocalTensor<float> qB1 = cf[128];
        LocalTensor<float> qB2 = cf[192];
        LocalTensor<float> kA1 = cf[256];
        LocalTensor<float> kA2 = cf[320];
        LocalTensor<float> kB1 = cf[384];
        LocalTensor<float> kB2 = cf[448];
        Mul(qA1, qGammaF[0], cosFr[0], 64, 1, binT);
        Mul(qA2, qGammaF[kHalf], cosFr[kHalf], 64, 1, binT);
        Mul(qB1, qGammaF[kHalf], sinFr[0], 64, 1, binT);
        Mul(qB2, qGammaF[0], sinFr[kHalf], 64, 1, binT);
        Mul(kA1, kGammaF[0], cosFr[0], 64, 1, binT);
        Mul(kA2, kGammaF[kHalf], cosFr[kHalf], 64, 1, binT);
        Mul(kB1, kGammaF[kHalf], sinFr[0], 64, 1, binT);
        Mul(kB2, kGammaF[0], sinFr[kHalf], 64, 1, binT);

        Mul(qsqr[0], qfr[kHalf], qB1, 64, kH, bpG);
        Mul(qfr[kHalf], qfr[kHalf], qA2, 64, kH, bpG);
        Mul(tempQr[kHalf], qfr[0], qB2, 64, kH, bpG);
        Mul(qfr[0], qfr[0], qA1, 64, kH, bpG);
        Sub(qfr[0], qfr[0], qsqr[0], 64, kH, bpHead);
        Add(qfr[kHalf], qfr[kHalf], tempQr[kHalf], 64, kH, bpHead);

        Mul(ksqr[0], kfr[kHalf], kB1, 64, kKVH, bpG);
        Mul(kfr[kHalf], kfr[kHalf], kA2, 64, kKVH, bpG);
        Mul(qsqr[kHalf], kfr[0], kB2, 64, kKVH, bpG);
        Mul(kfr[0], kfr[0], kA1, 64, kKVH, bpG);
        Sub(kfr[0], kfr[0], ksqr[0], 64, kKVH, bpHead);
        Add(kfr[kHalf], kfr[kHalf], qsqr[kHalf], 64, kKVH, bpHead);
    }

    Cast(outQ, qf, RoundMode::CAST_RINT, 2 * kQ);
    Cast(outK, kf, RoundMode::CAST_RINT, 2 * kKV);
    Cast(kf, outK, RoundMode::CAST_NONE, 2 * kKV);
    Cast(vf, inV, RoundMode::CAST_NONE, 2 * kKV);
    Mul(kf, kf, kInvL, 2 * kKV);
    Mul(vf, vf, vInvL, 2 * kKV);
    Cast(kh, kf, RoundMode::CAST_RINT, 2 * kKV);
    Cast(vh, vf, RoundMode::CAST_RINT, 2 * kKV);
    // clamp 移到 half（±127 在 half 精确；与 fp32 clamp→half 逐位一致），half 吞吐 2x
    Maxs(kh, kh, static_cast<half>(-127.0f), 2 * kKV);
    Mins(kh, kh, static_cast<half>(127.0f), 2 * kKV);
    Maxs(vh, vh, static_cast<half>(-127.0f), 2 * kKV);
    Mins(vh, vh, static_cast<half>(127.0f), 2 * kKV);
    Cast(kI8, kh, RoundMode::CAST_RINT, 2 * kKV);
    Cast(vI8, vh, RoundMode::CAST_RINT, 2 * kKV);
}

extern "C" __global__ __aicore__ void split_qkv_norm_rope_kv(
    GM_ADDR qkv, GM_ADDR sin, GM_ADDR cos, GM_ADDR q_weight, GM_ADDR k_weight,
    GM_ADDR k_cache, GM_ADDR v_cache, GM_ADDR slots, GM_ADDR k_inv, GM_ADDR v_inv,
    GM_ADDR q_out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SplitQkvNormRopeKvTilingData);
    GET_TILING_DATA(tilingData, tiling);

    const int32_t rows = static_cast<int32_t>(tilingData.rows);
    const int32_t blocks = static_cast<int32_t>(GetBlockNum());
    const int32_t blk = static_cast<int32_t>(GetBlockIdx());
    if (rows <= 0) {
        return;
    }
    const int32_t rpb = (rows + blocks - 1) / blocks;
    const int32_t start = blk * rpb;
    int32_t end = start + rpb;
    if (end > rows) {
        end = rows;
    }
    if (start >= end) {
        return;
    }

    GlobalTensor<bfloat16_t> qkvGm, sinGm, cosGm, qwGm, kwGm;
    GlobalTensor<bfloat16_t> qOutGm;
    GlobalTensor<int8_t> kCacheGm, vCacheGm;
    GlobalTensor<int64_t> slotsGm;
    GlobalTensor<float> kInvGm, vInvGm;
    qkvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qkv));
    sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(sin));
    cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(cos));
    qwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q_weight));
    kwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k_weight));
    kCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(k_cache));
    vCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(v_cache));
    slotsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(slots));
    kInvGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(k_inv));
    vInvGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(v_inv));
    qOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q_out));

    TPipe pipe;
    TBuf<TPosition::VECCALC> inQBuf0, inQBuf1, inKBuf0, inKBuf1, inVBuf0, inVBuf1;
    TBuf<TPosition::VECCALC> sinBfBuf0, sinBfBuf1, cosBfBuf0, cosBfBuf1;
    TBuf<TPosition::VECCALC> outQBuf0, outQBuf1, outKBuf0, outKBuf1;
    TBuf<TPosition::VECCALC> kI8Buf0, kI8Buf1, vI8Buf0, vI8Buf1;
    TBuf<TPosition::VECCALC> qfBuf, kfBuf, qsqBuf, ksqBuf, tempQBuf, halfBuf, redBuf;
    TBuf<TPosition::VECCALC> rstdBrcbBuf, qwBfBuf, kwBfBuf, qGammaFBuf, kGammaFBuf;
    TBuf<TPosition::VECCALC> sinFBuf, cosFBuf, coefBuf, kInvBuf, vInvBuf, vfBuf, khBuf,
        vhBuf, slotsBuf;

    pipe.InitBuffer(inQBuf0, 2 * kQ * sizeof(bfloat16_t));
    pipe.InitBuffer(inQBuf1, 2 * kQ * sizeof(bfloat16_t));
    pipe.InitBuffer(inKBuf0, 2 * kKV * sizeof(bfloat16_t));
    pipe.InitBuffer(inKBuf1, 2 * kKV * sizeof(bfloat16_t));
    pipe.InitBuffer(inVBuf0, 2 * kKV * sizeof(bfloat16_t));
    pipe.InitBuffer(inVBuf1, 2 * kKV * sizeof(bfloat16_t));
    pipe.InitBuffer(sinBfBuf0, 2 * kD * sizeof(bfloat16_t));
    pipe.InitBuffer(sinBfBuf1, 2 * kD * sizeof(bfloat16_t));
    pipe.InitBuffer(cosBfBuf0, 2 * kD * sizeof(bfloat16_t));
    pipe.InitBuffer(cosBfBuf1, 2 * kD * sizeof(bfloat16_t));
    pipe.InitBuffer(outQBuf0, 2 * kQ * sizeof(bfloat16_t));
    pipe.InitBuffer(outQBuf1, 2 * kQ * sizeof(bfloat16_t));
    pipe.InitBuffer(outKBuf0, 2 * kKV * sizeof(bfloat16_t));
    pipe.InitBuffer(outKBuf1, 2 * kKV * sizeof(bfloat16_t));
    pipe.InitBuffer(kI8Buf0, 2 * kKV * sizeof(int8_t));
    pipe.InitBuffer(kI8Buf1, 2 * kKV * sizeof(int8_t));
    pipe.InitBuffer(vI8Buf0, 2 * kKV * sizeof(int8_t));
    pipe.InitBuffer(vI8Buf1, 2 * kKV * sizeof(int8_t));
    pipe.InitBuffer(qfBuf, 2 * kQ * sizeof(float));
    pipe.InitBuffer(kfBuf, 2 * kKV * sizeof(float));
    pipe.InitBuffer(qsqBuf, 2 * kQ * sizeof(float));
    pipe.InitBuffer(ksqBuf, 2 * kKV * sizeof(float));
    pipe.InitBuffer(tempQBuf, 2 * kQ * sizeof(float));
    pipe.InitBuffer(halfBuf, kQ * sizeof(float));  // 2 行 × 16 head × 64
    pipe.InitBuffer(redBuf, 1024 * sizeof(float));
    pipe.InitBuffer(rstdBrcbBuf, 512 * sizeof(float));
    pipe.InitBuffer(qwBfBuf, kD * sizeof(bfloat16_t));
    pipe.InitBuffer(kwBfBuf, kD * sizeof(bfloat16_t));
    pipe.InitBuffer(qGammaFBuf, kD * sizeof(float));
    pipe.InitBuffer(kGammaFBuf, kD * sizeof(float));
    pipe.InitBuffer(sinFBuf, 2 * kD * sizeof(float));
    pipe.InitBuffer(cosFBuf, 2 * kD * sizeof(float));
    pipe.InitBuffer(coefBuf, 2 * 512 * sizeof(float));
    pipe.InitBuffer(kInvBuf, 2 * kKV * sizeof(float));
    pipe.InitBuffer(vInvBuf, 2 * kKV * sizeof(float));
    pipe.InitBuffer(vfBuf, 2 * kKV * sizeof(float));
    pipe.InitBuffer(khBuf, 2 * kKV * sizeof(half));
    pipe.InitBuffer(vhBuf, 2 * kKV * sizeof(half));
    pipe.InitBuffer(slotsBuf, 256 * sizeof(int64_t));

    LocalTensor<bfloat16_t> inQA = inQBuf0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> inQB = inQBuf1.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> inKA = inKBuf0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> inKB = inKBuf1.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> inVA = inVBuf0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> inVB = inVBuf1.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> sinBfA = sinBfBuf0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> sinBfB = sinBfBuf1.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> cosBfA = cosBfBuf0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> cosBfB = cosBfBuf1.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> outQA = outQBuf0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> outQB = outQBuf1.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> outKA = outKBuf0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> outKB = outKBuf1.Get<bfloat16_t>();
    LocalTensor<int8_t> kI8A = kI8Buf0.Get<int8_t>();
    LocalTensor<int8_t> kI8B = kI8Buf1.Get<int8_t>();
    LocalTensor<int8_t> vI8A = vI8Buf0.Get<int8_t>();
    LocalTensor<int8_t> vI8B = vI8Buf1.Get<int8_t>();
    LocalTensor<int64_t> slotsL = slotsBuf.Get<int64_t>();

    LocalTensor<float> qf = qfBuf.Get<float>();
    LocalTensor<float> kf = kfBuf.Get<float>();
    LocalTensor<float> qsq = qsqBuf.Get<float>();
    LocalTensor<float> ksq = ksqBuf.Get<float>();
    LocalTensor<float> tempQ = tempQBuf.Get<float>();
    LocalTensor<float> halfL = halfBuf.Get<float>();
    LocalTensor<float> red = redBuf.Get<float>();
    LocalTensor<float> rstdBrcb = rstdBrcbBuf.Get<float>();
    LocalTensor<bfloat16_t> qwBf = qwBfBuf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> kwBf = kwBfBuf.Get<bfloat16_t>();
    LocalTensor<float> qGammaF = qGammaFBuf.Get<float>();
    LocalTensor<float> kGammaF = kGammaFBuf.Get<float>();
    LocalTensor<float> sinF = sinFBuf.Get<float>();
    LocalTensor<float> cosF = cosFBuf.Get<float>();
    LocalTensor<float> coef = coefBuf.Get<float>();
    LocalTensor<float> kInvL = kInvBuf.Get<float>();
    LocalTensor<float> vInvL = vInvBuf.Get<float>();
    LocalTensor<float> vf = vfBuf.Get<float>();
    LocalTensor<half> kh = khBuf.Get<half>();
    LocalTensor<half> vh = vhBuf.Get<half>();

    // 初始化：gamma / k_inv / v_inv（重复两份供两行批量乘）；red[0..63] 置 1 防 NaN
    DataCopy(qwBf, qwGm[0], kD);
    DataCopy(kwBf, kwGm[0], kD);
    DataCopy(kInvL, kInvGm[0], kKV);
    DataCopy(kInvL[kKV], kInvGm[0], kKV);
    DataCopy(vInvL, vInvGm[0], kKV);
    DataCopy(vInvL[kKV], vInvGm[0], kKV);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    Cast(qGammaF, qwBf, RoundMode::CAST_NONE, kD);
    Cast(kGammaF, kwBf, RoundMode::CAST_NONE, kD);
    Duplicate(red, 1.0f, 64);

    const int32_t n = end - start;
    if (n > 256) {
        return;
    }
    {
        DataCopyExtParams ext{1, static_cast<uint32_t>(n * sizeof(int64_t)), 0, 0, 0};
        DataCopyPadExtParams<int64_t> pad{false, 0, 0, 0};
        DataCopyPad(slotsL, slotsGm[start], ext, pad);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
    }

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    const DataCopyParams qp{2, static_cast<uint16_t>(kQ * sizeof(bfloat16_t) / 32),
                            static_cast<uint16_t>((kTotal - kQ) * sizeof(bfloat16_t) / 32),
                            0};
    const DataCopyParams kp{2, static_cast<uint16_t>(kKV * sizeof(bfloat16_t) / 32),
                            static_cast<uint16_t>((kTotal - kKV) * sizeof(bfloat16_t) / 32),
                            0};

    const int32_t ntiles = (n + 1) / 2;
    // 预取第 0 个 tile（最多 2 行）到 slot 0
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    {
        const int32_t rt0 = (n < 2) ? n : 2;
        DataCopyParams q0 = qp;
        q0.blockCount = static_cast<uint16_t>(rt0);
        DataCopyParams k0 = kp;
        k0.blockCount = static_cast<uint16_t>(rt0);
        DataCopy(inQA, qkvGm[static_cast<int64_t>(start) * kTotal], q0);
        DataCopy(inKA, qkvGm[static_cast<int64_t>(start) * kTotal + kQ], k0);
        DataCopy(inVA, qkvGm[static_cast<int64_t>(start) * kTotal + kQ + kKV], k0);
        DataCopy(sinBfA, sinGm[static_cast<int64_t>(start) * kD], rt0 * kD);
        DataCopy(cosBfA, cosGm[static_cast<int64_t>(start) * kD], rt0 * kD);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    for (int32_t t = 0; t < ntiles; ++t) {
        const int32_t row = start + t * 2;
        const int32_t k0 = t * 2;
        const int32_t rt = (n - k0 < 2) ? (n - k0) : 2;
        const bool curA = ((t & 1) == 0);
        const event_t evP = curA ? EVENT_ID0 : EVENT_ID1;
        const event_t evQ = curA ? EVENT_ID1 : EVENT_ID0;

        if (t + 1 < ntiles) {
            const int32_t rowN = row + 2;
            const int32_t rtN = (n - (t + 1) * 2 < 2) ? (n - (t + 1) * 2) : 2;
            WaitFlag<HardEvent::V_MTE2>(evQ);
            WaitFlag<HardEvent::MTE3_MTE2>(evQ);
            DataCopyParams qn = qp;
            qn.blockCount = static_cast<uint16_t>(rtN);
            DataCopyParams kn = kp;
            kn.blockCount = static_cast<uint16_t>(rtN);
            if (curA) {
                DataCopy(inQB, qkvGm[static_cast<int64_t>(rowN) * kTotal], qn);
                DataCopy(inKB, qkvGm[static_cast<int64_t>(rowN) * kTotal + kQ], kn);
                DataCopy(inVB, qkvGm[static_cast<int64_t>(rowN) * kTotal + kQ + kKV], kn);
                DataCopy(sinBfB, sinGm[static_cast<int64_t>(rowN) * kD], rtN * kD);
                DataCopy(cosBfB, cosGm[static_cast<int64_t>(rowN) * kD], rtN * kD);
            } else {
                DataCopy(inQA, qkvGm[static_cast<int64_t>(rowN) * kTotal], qn);
                DataCopy(inKA, qkvGm[static_cast<int64_t>(rowN) * kTotal + kQ], kn);
                DataCopy(inVA, qkvGm[static_cast<int64_t>(rowN) * kTotal + kQ + kKV], kn);
                DataCopy(sinBfA, sinGm[static_cast<int64_t>(rowN) * kD], rtN * kD);
                DataCopy(cosBfA, cosGm[static_cast<int64_t>(rowN) * kD], rtN * kD);
            }
            SetFlag<HardEvent::MTE2_V>(evQ);
        }

        LocalTensor<bfloat16_t> inQ = curA ? inQA : inQB;
        LocalTensor<bfloat16_t> inK = curA ? inKA : inKB;
        LocalTensor<bfloat16_t> inV = curA ? inVA : inVB;
        LocalTensor<bfloat16_t> sinBf = curA ? sinBfA : sinBfB;
        LocalTensor<bfloat16_t> cosBf = curA ? cosBfA : cosBfB;
        LocalTensor<bfloat16_t> outQ = curA ? outQA : outQB;
        LocalTensor<bfloat16_t> outK = curA ? outKA : outKB;
        LocalTensor<int8_t> kI8 = curA ? kI8A : kI8B;
        LocalTensor<int8_t> vI8 = curA ? vI8A : vI8B;

        WaitFlag<HardEvent::MTE2_V>(evP);
        WaitFlag<HardEvent::MTE3_V>(evP);
        if (rt == 2) {
            qkv_kv_two_rows(inQ, inK, inV, sinBf, cosBf, outQ, outK, kI8, vI8,
                            qf, kf, qsq, ksq, tempQ, halfL, red, rstdBrcb, vf, kh, vh,
                            qGammaF, kGammaF, sinF, cosF, coef, kInvL, vInvL);
        } else {
            qkv_kv_one_row(inQ, inK, inV, sinBf, cosBf, outQ, outK, kI8, vI8,
                           qf, kf, qsq, ksq, tempQ, halfL, red, rstdBrcb, vf, kh, vh,
                           qGammaF, kGammaF, sinF, cosF, coef, kInvL, vInvL);
        }
        SetFlag<HardEvent::V_MTE2>(evP);
        SetFlag<HardEvent::V_MTE3>(evP);
        WaitFlag<HardEvent::V_MTE3>(evP);
        DataCopy(qOutGm[static_cast<int64_t>(row) * kQ], outQ, rt * kQ);
        for (int32_t r = 0; r < rt; ++r) {
            const int64_t slot = slotsL.GetValue(k0 + r);
            if (slot >= 0) {
                DataCopy(kCacheGm[slot * kKV], kI8[r * kKV], kKV);
                DataCopy(vCacheGm[slot * kKV], vI8[r * kKV], kKV);
            }
        }
        SetFlag<HardEvent::MTE3_V>(evP);
        SetFlag<HardEvent::MTE3_MTE2>(evP);
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}
