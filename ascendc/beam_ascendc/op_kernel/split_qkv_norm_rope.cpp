// SplitQkvNormRope v4：prefill 版 QKV split + Q/K RMSNorm + RoPE + V 直写。
//
// v4：两行打包批量向量链（与 decode SplitQkvNormRopeKv 同构）：
//   - strided DMA 把 2 行的 Q/K/V 分别打包成连续 inQ[2*kQ]/inK[2*kKV]/inV[2*kKV]，
//     sin/cos 连续 2*kD；向量链（Cast/Mul/归约/rstd 广播/Newton）以 2 行合并指令
//     执行（重复数 ×2，指令数减半），仅 RoPE 系数与逐 head 乘按行循环；
//   - 输出 outQ/outK 两行连续单次 DMA，V 由 inV 直接单次 DMA 写出；
//   - 数值语义与 v3 逐位一致（同操作序列/舍入/归约树）。
#include "kernel_operator.h"
#include "split_qkv_norm_rope_tiling.h"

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

// 单行处理（tile 仅剩 1 行时；与 v3 单行逐位一致）
__aicore__ inline void qkv_rope_one_row(
    const LocalTensor<bfloat16_t> &inQ, const LocalTensor<bfloat16_t> &inK,
    const LocalTensor<bfloat16_t> &sinBf, const LocalTensor<bfloat16_t> &cosBf,
    const LocalTensor<bfloat16_t> &outQ, const LocalTensor<bfloat16_t> &outK,
    const LocalTensor<float> &qf, const LocalTensor<float> &kf,
    const LocalTensor<float> &qsq, const LocalTensor<float> &ksq,
    const LocalTensor<float> &tempQ, const LocalTensor<float> &halfL,
    const LocalTensor<float> &red, const LocalTensor<float> &rstdBrcb,
    const LocalTensor<float> &qGammaF, const LocalTensor<float> &kGammaF,
    const LocalTensor<float> &sinF, const LocalTensor<float> &cosF,
    const LocalTensor<float> &coef)
{
    const UnaryRepeatParams upT(1, 1, 16, 16);
    const BinaryRepeatParams binT(1, 1, 1, 16, 16, 16);
    const BinaryRepeatParams bpFold(1, 1, 1, 8, 16, 16);
    const BinaryRepeatParams bpG(1, 1, 1, 16, 16, 0);
    const BinaryRepeatParams bpBrc(1, 1, 0, 16, 16, 1);
    const BinaryRepeatParams bpHead(1, 1, 1, 16, 16, 16);
    const BrcbRepeatParams brcbP(1, 8);

    LocalTensor<float> sumQ = red[0];
    LocalTensor<float> sumK = red[16];
    LocalTensor<float> sum = red[0];
    LocalTensor<float> rstd = red[32];
    LocalTensor<float> tmp = red[64];
    LocalTensor<float> blkQ = red[128];
    LocalTensor<float> blkK = red[256];
    LocalTensor<float> rstdBrcbQ = rstdBrcb[0];
    LocalTensor<float> rstdBrcbK = rstdBrcb[128];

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

    Muls(sum, sum, kInvD, 32, 1, upT);
    Adds(sum, sum, kEps, 32, 1, upT);
    Rsqrt(rstd, sum, 32, 1, upT);
    Mul(tmp, rstd, rstd, 32, 1, binT);
    Mul(tmp, tmp, sum, 32, 1, binT);
    Muls(tmp, tmp, -0.5f, 32, 1, upT);
    Adds(tmp, tmp, 1.5f, 32, 1, upT);
    Mul(rstd, rstd, tmp, 32, 1, binT);

    Brcb(rstdBrcbQ, rstd, 2, brcbP);
    Brcb(rstdBrcbK, rstd[16], 1, brcbP);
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
}

// 两行批量处理：输入/输出均为 2 行连续打包
__aicore__ inline void qkv_rope_two_rows(
    const LocalTensor<bfloat16_t> &inQ, const LocalTensor<bfloat16_t> &inK,
    const LocalTensor<bfloat16_t> &sinBf, const LocalTensor<bfloat16_t> &cosBf,
    const LocalTensor<bfloat16_t> &outQ, const LocalTensor<bfloat16_t> &outK,
    const LocalTensor<float> &qf, const LocalTensor<float> &kf,
    const LocalTensor<float> &qsq, const LocalTensor<float> &ksq,
    const LocalTensor<float> &tempQ, const LocalTensor<float> &halfL,
    const LocalTensor<float> &red, const LocalTensor<float> &rstdBrcb,
    const LocalTensor<float> &qGammaF, const LocalTensor<float> &kGammaF,
    const LocalTensor<float> &sinF, const LocalTensor<float> &cosF,
    const LocalTensor<float> &coef)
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

    // 两行 RoPE 系数合并：一次 repeat=2（dst 行距 64 floats、src0 gamma
    // 广播 stride 0、src1 sin/cos 行距 128 floats）算两行，16 条小向量指令 → 8 条。
    // 布局：coef 分 8 槽 ×128 floats，每槽 [row0 64, row1 64]。
    const BinaryRepeatParams bpCoef(1, 1, 1, 8, 0, 16);
    LocalTensor<float> qA1p = coef[0];
    LocalTensor<float> qA2p = coef[128];
    LocalTensor<float> qB1p = coef[256];
    LocalTensor<float> qB2p = coef[384];
    LocalTensor<float> kA1p = coef[512];
    LocalTensor<float> kA2p = coef[640];
    LocalTensor<float> kB1p = coef[768];
    LocalTensor<float> kB2p = coef[896];
    Mul(qA1p, qGammaF[0], cosF[0], 64, 2, bpCoef);
    Mul(qA2p, qGammaF[kHalf], cosF[kHalf], 64, 2, bpCoef);
    Mul(qB1p, qGammaF[kHalf], sinF[0], 64, 2, bpCoef);
    Mul(qB2p, qGammaF[0], sinF[kHalf], 64, 2, bpCoef);
    Mul(kA1p, kGammaF[0], cosF[0], 64, 2, bpCoef);
    Mul(kA2p, kGammaF[kHalf], cosF[kHalf], 64, 2, bpCoef);
    Mul(kB1p, kGammaF[kHalf], sinF[0], 64, 2, bpCoef);
    Mul(kB2p, kGammaF[0], sinF[kHalf], 64, 2, bpCoef);
    for (int32_t r = 0; r < 2; ++r) {
        LocalTensor<float> qfr = qf[r * kQ];
        LocalTensor<float> qsqr = qsq[r * kQ];
        LocalTensor<float> tempQr = tempQ[r * kQ];
        LocalTensor<float> kfr = kf[r * kKV];
        LocalTensor<float> ksqr = ksq[r * kKV];
        int32_t ro = r * 64;
        LocalTensor<float> qA1 = qA1p[ro];
        LocalTensor<float> qA2 = qA2p[ro];
        LocalTensor<float> qB1 = qB1p[ro];
        LocalTensor<float> qB2 = qB2p[ro];
        LocalTensor<float> kA1 = kA1p[ro];
        LocalTensor<float> kA2 = kA2p[ro];
        LocalTensor<float> kB1 = kB1p[ro];
        LocalTensor<float> kB2 = kB2p[ro];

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
}

extern "C" __global__ __aicore__ void split_qkv_norm_rope(
    GM_ADDR qkv, GM_ADDR sin, GM_ADDR cos, GM_ADDR q_weight, GM_ADDR k_weight,
    GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SplitQkvNormRopeTilingData);
    GET_TILING_DATA(tilingData, tiling);

    const int32_t rows = static_cast<int32_t>(tilingData.rows);
    const int32_t blocks = static_cast<int32_t>(tilingData.blocks);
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
    GlobalTensor<bfloat16_t> qOutGm, kOutGm, vOutGm;
    qkvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qkv));
    sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(sin));
    cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(cos));
    qwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q_weight));
    kwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k_weight));
    qOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q_out));
    kOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k_out));
    vOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(v_out));

    TPipe pipe;
    TBuf<TPosition::VECCALC> inQBuf0, inQBuf1, inKBuf0, inKBuf1, inVBuf0, inVBuf1;
    TBuf<TPosition::VECCALC> sinBfBuf0, sinBfBuf1, cosBfBuf0, cosBfBuf1;
    TBuf<TPosition::VECCALC> outQBuf0, outQBuf1, outKBuf0, outKBuf1;
    TBuf<TPosition::VECCALC> qfBuf, kfBuf, qsqBuf, ksqBuf, tempQBuf, halfBuf, redBuf;
    TBuf<TPosition::VECCALC> rstdBrcbBuf, qwBfBuf, kwBfBuf, qGammaFBuf, kGammaFBuf;
    TBuf<TPosition::VECCALC> sinFBuf, cosFBuf, coefBuf;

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
    pipe.InitBuffer(qfBuf, 2 * kQ * sizeof(float));
    pipe.InitBuffer(kfBuf, 2 * kKV * sizeof(float));
    pipe.InitBuffer(qsqBuf, 2 * kQ * sizeof(float));
    pipe.InitBuffer(ksqBuf, 2 * kKV * sizeof(float));
    pipe.InitBuffer(tempQBuf, 2 * kQ * sizeof(float));
    pipe.InitBuffer(halfBuf, kQ * sizeof(float));
    pipe.InitBuffer(redBuf, 1024 * sizeof(float));
    pipe.InitBuffer(rstdBrcbBuf, 512 * sizeof(float));
    pipe.InitBuffer(qwBfBuf, kD * sizeof(bfloat16_t));
    pipe.InitBuffer(kwBfBuf, kD * sizeof(bfloat16_t));
    pipe.InitBuffer(qGammaFBuf, kD * sizeof(float));
    pipe.InitBuffer(kGammaFBuf, kD * sizeof(float));
    pipe.InitBuffer(sinFBuf, 2 * kD * sizeof(float));
    pipe.InitBuffer(cosFBuf, 2 * kD * sizeof(float));
    pipe.InitBuffer(coefBuf, 2 * 512 * sizeof(float));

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

    // 初始化：搬入 gamma，转 float；red[0..63] 置 1（pad 路防 NaN）
    DataCopy(qwBf, qwGm[0], kD);
    DataCopy(kwBf, kwGm[0], kD);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    Cast(qGammaF, qwBf, RoundMode::CAST_NONE, kD);
    Cast(kGammaF, kwBf, RoundMode::CAST_NONE, kD);
    Duplicate(red, 1.0f, 64);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    const DataCopyParams qp{
        2, static_cast<uint16_t>(kQ * sizeof(bfloat16_t) / 32),
        static_cast<uint16_t>((kTotal - kQ) * sizeof(bfloat16_t) / 32), 0};
    const DataCopyParams kp{
        2, static_cast<uint16_t>(kKV * sizeof(bfloat16_t) / 32),
        static_cast<uint16_t>((kTotal - kKV) * sizeof(bfloat16_t) / 32), 0};

    const int32_t n = end - start;
    const int32_t ntiles = (n + 1) / 2;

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
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);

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
            SetFlag<HardEvent::MTE2_MTE3>(evQ);
        }

        LocalTensor<bfloat16_t> inQ = curA ? inQA : inQB;
        LocalTensor<bfloat16_t> inK = curA ? inKA : inKB;
        LocalTensor<bfloat16_t> inV = curA ? inVA : inVB;
        LocalTensor<bfloat16_t> sinBf = curA ? sinBfA : sinBfB;
        LocalTensor<bfloat16_t> cosBf = curA ? cosBfA : cosBfB;
        LocalTensor<bfloat16_t> outQ = curA ? outQA : outQB;
        LocalTensor<bfloat16_t> outK = curA ? outKA : outKB;

        WaitFlag<HardEvent::MTE2_V>(evP);
        WaitFlag<HardEvent::MTE3_V>(evP);
        if (rt == 2) {
            qkv_rope_two_rows(
                inQ, inK, sinBf, cosBf, outQ, outK,
                qf, kf, qsq, ksq, tempQ, halfL, red, rstdBrcb,
                qGammaF, kGammaF, sinF, cosF, coef);
        } else {
            qkv_rope_one_row(
                inQ, inK, sinBf, cosBf, outQ, outK,
                qf, kf, qsq, ksq, tempQ, halfL, red, rstdBrcb,
                qGammaF, kGammaF, sinF, cosF, coef);
        }
        SetFlag<HardEvent::V_MTE2>(evP);
        SetFlag<HardEvent::V_MTE3>(evP);
        WaitFlag<HardEvent::V_MTE3>(evP);
        DataCopy(qOutGm[static_cast<int64_t>(row) * kQ], outQ, rt * kQ);
        DataCopy(kOutGm[static_cast<int64_t>(row) * kKV], outK, rt * kKV);
        WaitFlag<HardEvent::MTE2_MTE3>(evP);
        DataCopy(vOutGm[static_cast<int64_t>(row) * kKV], inV, rt * kKV);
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
