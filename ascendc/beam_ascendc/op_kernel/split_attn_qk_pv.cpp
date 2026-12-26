// SplitAttnQkPv：融合 SplitQkvNormRopeKv + GrpAttnQkPv 单 MIX kernel（20 block）。
// Phase S（AIV）：QKV split + Q/K norm + RoPE + K/V int8 量化写 cache + Q 直写 qStage half。
// Phase A/B/C 同 GrpAttnQkPv：QK → softmax/PV → Asm。
// 阶段 A：AIV 做 q staging + K gather（int8→half），AIC 做 Q·K^T → S（fp32）。
// 阶段 B：AIV 做 mask/SoftMax + V gather（int8→half）→ P，AIC 做 P·V → O（fp16）。
// 两阶段共享一次 MIX kernel 启动开销（省 ~13us/层），并通过 CrossCore 旗标让
// QK matmul(g1) 与 PV AIV(g0) 重叠：
//   flag it (0/1)      : AIV staging 完成 → AIC QK matmul
//   flag 2+it (2/3)    : AIC QK matmul(S 写完) → AIV PV 读 S
//   flag 4+it (4/5)    : AIV P 写完 → AIC PV matmul
#include "kernel_operator.h"
#include <cstdint>
#include "grp_attn_qk_pv_tiling.h"
#include "adv_api/matmul_intf.h"
#include "adv_api/matmul/matmul.h"
#include "adv_api/activation/softmax.h"

using namespace AscendC;


namespace {
constexpr int32_t kH = 16;
constexpr int32_t kKVH = 8;
constexpr int32_t kD = 128;
constexpr int32_t kBW = 4;
constexpr int32_t kHeads = 2;
constexpr int32_t kRows = kBW * kHeads;
constexpr int32_t kMP = 16;
constexpr int32_t kSM = 24;
constexpr int32_t kQkvW = kKVH * kD;
constexpr int32_t kOutRow = kH * kD;            // 2048：out 每行（16 head × 128）
constexpr int32_t kHeadElems = kRows * kD;      // 1024：O 每 head 有效 8 行
constexpr int32_t kAllElems = kKVH * kHeadElems;  // 8192：整组 8 个 kv head
constexpr int32_t kChunk = 12;
constexpr int32_t kChunkPv = 20;
constexpr float kNegInf = -3.4e38f;
constexpr int32_t kMaxG = 512;
constexpr int32_t kMaxRows = 2048;
__aicore__ inline void FillWindow(const LocalTensor<float>& row, int32_t a, int32_t b,
                                  float val)
{
    if (a >= b) {
        return;
    }
    int32_t c0 = a & ~7;
    uint64_t maskArr[2];
    while (c0 < b) {
        int32_t lo = a - c0;
        if (lo < 0) {
            lo = 0;
        }
        int32_t hi = b - c0;
        if (hi > 64) {
            hi = 64;
        }
        uint64_t bits;
        if (lo <= 0 && hi >= 64) {
            bits = ~0ULL;
        } else {
            const uint64_t highMask =
                (hi >= 64) ? ~0ULL : ((1ULL << static_cast<uint32_t>(hi)) - 1ULL);
            const uint64_t lowMask =
                (lo <= 0) ? 0ULL : ((1ULL << static_cast<uint32_t>(lo)) - 1ULL);
            bits = highMask & ~lowMask;
        }
        maskArr[0] = bits;
        maskArr[1] = 0ULL;
        Duplicate(row[c0], val, maskArr, static_cast<uint8_t>(1),
                  static_cast<uint16_t>(1), static_cast<uint8_t>(1));
        c0 += 64;
    }
}
}  // namespace

using A_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, half, false, LayoutMode::NORMAL>;
using B_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, half, true, LayoutMode::BSNGD>;
using C_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, float, false, LayoutMode::NORMAL>;
using BIAS_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, float, false, LayoutMode::NORMAL>;
__aicore__ constexpr MatmulConfig MakeQkBatchCfg()
{
    MatmulConfig c = CFG_NORM;
    c.isBiasBatch = false;
    return c;
}
constexpr MatmulConfig kQkBatchCfg = MakeQkBatchCfg();

using PV_A_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, half, false, LayoutMode::NORMAL>;
using PV_B_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, half, false, LayoutMode::BSNGD>;
using PV_C_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, half, false, LayoutMode::NORMAL>;
using PV_BIAS_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, float, false, LayoutMode::NORMAL>;
__aicore__ constexpr MatmulConfig MakePvBatchCfg()
{
    MatmulConfig c = CFG_NORM;
    c.isBiasBatch = false;
    return c;
}
constexpr MatmulConfig kPvBatchCfg = MakePvBatchCfg();


// ===== Phase S（融合 SplitQkvNormRopeKv）常量与 2 行打包向量链 =====
namespace {
constexpr int32_t kSplitQ = kH * kD;                    // 2048
constexpr int32_t kSplitKV = kKVH * kD;                 // 1024
constexpr int32_t kSplitTotal = kSplitQ + 2 * kSplitKV; // 4096
constexpr int32_t kSplitD2 = kD / 2;                    // 64
constexpr float kSplitEps = 1e-6f;
constexpr float kSplitInvD = 1.0f / 128.0f;

__aicore__ inline void split_load_tile(
    const GlobalTensor<bfloat16_t> &qkvGm, const GlobalTensor<bfloat16_t> &sinGm,
    const GlobalTensor<bfloat16_t> &cosGm, int32_t rowBase,
    const LocalTensor<bfloat16_t> &inQ, const LocalTensor<bfloat16_t> &inK,
    const LocalTensor<bfloat16_t> &inV, const LocalTensor<bfloat16_t> &sinBf,
    const LocalTensor<bfloat16_t> &cosBf)
{
    const DataCopyParams qp{2, static_cast<uint16_t>(kSplitQ * sizeof(bfloat16_t) / 32),
                            static_cast<uint16_t>((kSplitTotal - kSplitQ) * sizeof(bfloat16_t) / 32),
                            0};
    const DataCopyParams kp{2, static_cast<uint16_t>(kSplitKV * sizeof(bfloat16_t) / 32),
                            static_cast<uint16_t>((kSplitTotal - kSplitKV) * sizeof(bfloat16_t) / 32),
                            0};
    DataCopy(inQ, qkvGm[static_cast<int64_t>(rowBase) * kSplitTotal], qp);
    DataCopy(inK, qkvGm[static_cast<int64_t>(rowBase) * kSplitTotal + kSplitQ], kp);
    DataCopy(inV, qkvGm[static_cast<int64_t>(rowBase) * kSplitTotal + kSplitQ + kSplitKV], kp);
    DataCopy(sinBf, sinGm[static_cast<int64_t>(rowBase) * kD], 2 * kD);
    DataCopy(cosBf, cosGm[static_cast<int64_t>(rowBase) * kD], 2 * kD);
}

// 2 行打包：Q/K RMSNorm + RoPE + Q×q_scale 输出 half（写 qStage）+ K/V int8 量化。
// q 路径保留 bf16 舍入（Cast RINT bf16→Cast NONE fp32）以与原两段路径逐位一致。
__aicore__ inline void split_two_rows(
    const LocalTensor<bfloat16_t> &inQ, const LocalTensor<bfloat16_t> &inK,
    const LocalTensor<bfloat16_t> &inV, const LocalTensor<bfloat16_t> &sinBf,
    const LocalTensor<bfloat16_t> &cosBf, const LocalTensor<float> &qScaleF,
    const LocalTensor<float> &qGammaF, const LocalTensor<float> &kGammaF,
    const LocalTensor<float> &kInvL, const LocalTensor<float> &vInvL,
    const LocalTensor<half> &qHalf, const LocalTensor<int8_t> &kI8,
    const LocalTensor<int8_t> &vI8, const LocalTensor<float> &qf,
    const LocalTensor<float> &kf, const LocalTensor<float> &qsq,
    const LocalTensor<float> &ksq, const LocalTensor<float> &tempQ,
    const LocalTensor<float> &halfL, const LocalTensor<float> &halfK,
    const LocalTensor<float> &red,
    const LocalTensor<float> &rstdBrcb, const LocalTensor<half> &kh,
    const LocalTensor<half> &vh, const LocalTensor<float> &sinF,
    const LocalTensor<float> &cosF, const LocalTensor<float> &coef)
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

    // Q/K 两条独立链交错下发（隐藏向量流水延迟）；每元素操作序列不变，
    // 结果与逐链顺序执行逐位一致。
    Cast(qf, inQ, RoundMode::CAST_NONE, 2 * kSplitQ);
    Cast(kf, inK, RoundMode::CAST_NONE, 2 * kSplitKV);
    Cast(sinF, sinBf, RoundMode::CAST_NONE, 2 * kD);
    Cast(cosF, cosBf, RoundMode::CAST_NONE, 2 * kD);

    Mul(qsq, qf, qf, 2 * kSplitQ);
    Mul(ksq, kf, kf, 2 * kSplitKV);
    Add(halfL, qsq[0], qsq[kSplitD2], kSplitD2, 2 * kH, bpFold);
    Add(halfK, ksq[0], ksq[kSplitD2], kSplitD2, 2 * kKVH, bpFold);
    BlockReduceSum(blkQ, halfL, 2 * kH, kSplitD2, 1, 1, 8);
    BlockReduceSum(blkK, halfK, 2 * kKVH, kSplitD2, 1, 1, 8);
    BlockReduceSum(sumQ, blkQ, 4, kSplitD2, 1, 1, 8);
    BlockReduceSum(sumK, blkK, 2, kSplitD2, 1, 1, 8);

    Muls(sum, sum, kSplitInvD, 64, 1, upT);
    Adds(sum, sum, kSplitEps, 64, 1, upT);
    Rsqrt(rstd, sum, 64, 1, upT);
    Mul(tmp, rstd, rstd, 64, 1, binT);
    Mul(tmp, tmp, sum, 64, 1, binT);
    Muls(tmp, tmp, -0.5f, 64, 1, upT);
    Adds(tmp, tmp, 1.5f, 64, 1, upT);
    Mul(rstd, rstd, tmp, 64, 1, binT);

    Brcb(rstdBrcbQ, rstd, 4, brcbP);
    Brcb(rstdBrcbK, rstd[32], 2, brcbP);
    Mul(qf[0], qf[0], rstdBrcbQ, kSplitD2, 2 * kH, bpBrc);
    Mul(kf[0], kf[0], rstdBrcbK, kSplitD2, 2 * kKVH, bpBrc);
    Mul(qf[kSplitD2], qf[kSplitD2], rstdBrcbQ, kSplitD2, 2 * kH, bpBrc);
    Mul(kf[kSplitD2], kf[kSplitD2], rstdBrcbK, kSplitD2, 2 * kKVH, bpBrc);

    // 两行 RoPE：行 0/行 1 独立链交错（系数 16 个小乘 → Q 两行 → K 两行）。
    LocalTensor<float> cf0 = coef[0];
    LocalTensor<float> cf1 = coef[512];
    LocalTensor<float> sin0 = sinF[0];
    LocalTensor<float> sin1 = sinF[kD];
    LocalTensor<float> cos0 = cosF[0];
    LocalTensor<float> cos1 = cosF[kD];
    LocalTensor<float> qA1_0 = cf0[0];
    LocalTensor<float> qA2_0 = cf0[64];
    LocalTensor<float> qB1_0 = cf0[128];
    LocalTensor<float> qB2_0 = cf0[192];
    LocalTensor<float> kA1_0 = cf0[256];
    LocalTensor<float> kA2_0 = cf0[320];
    LocalTensor<float> kB1_0 = cf0[384];
    LocalTensor<float> kB2_0 = cf0[448];
    LocalTensor<float> qA1_1 = cf1[0];
    LocalTensor<float> qA2_1 = cf1[64];
    LocalTensor<float> qB1_1 = cf1[128];
    LocalTensor<float> qB2_1 = cf1[192];
    LocalTensor<float> kA1_1 = cf1[256];
    LocalTensor<float> kA2_1 = cf1[320];
    LocalTensor<float> kB1_1 = cf1[384];
    LocalTensor<float> kB2_1 = cf1[448];
    Mul(qA1_0, qGammaF[0], cos0[0], 64, 1, binT);
    Mul(qA1_1, qGammaF[0], cos1[0], 64, 1, binT);
    Mul(kA1_0, kGammaF[0], cos0[0], 64, 1, binT);
    Mul(kA1_1, kGammaF[0], cos1[0], 64, 1, binT);
    Mul(qA2_0, qGammaF[kSplitD2], cos0[kSplitD2], 64, 1, binT);
    Mul(qA2_1, qGammaF[kSplitD2], cos1[kSplitD2], 64, 1, binT);
    Mul(kA2_0, kGammaF[kSplitD2], cos0[kSplitD2], 64, 1, binT);
    Mul(kA2_1, kGammaF[kSplitD2], cos1[kSplitD2], 64, 1, binT);
    Mul(qB1_0, qGammaF[kSplitD2], sin0[0], 64, 1, binT);
    Mul(qB1_1, qGammaF[kSplitD2], sin1[0], 64, 1, binT);
    Mul(kB1_0, kGammaF[kSplitD2], sin0[0], 64, 1, binT);
    Mul(kB1_1, kGammaF[kSplitD2], sin1[0], 64, 1, binT);
    Mul(qB2_0, qGammaF[0], sin0[kSplitD2], 64, 1, binT);
    Mul(qB2_1, qGammaF[0], sin1[kSplitD2], 64, 1, binT);
    Mul(kB2_0, kGammaF[0], sin0[kSplitD2], 64, 1, binT);
    Mul(kB2_1, kGammaF[0], sin1[kSplitD2], 64, 1, binT);

    LocalTensor<float> qf0 = qf[0];
    LocalTensor<float> qf1 = qf[kSplitQ];
    LocalTensor<float> qsq0 = qsq[0];
    LocalTensor<float> qsq1 = qsq[kSplitQ];
    LocalTensor<float> tQ0 = tempQ[0];
    LocalTensor<float> tQ1 = tempQ[kSplitQ];
    LocalTensor<float> kf0 = kf[0];
    LocalTensor<float> kf1 = kf[kSplitKV];
    LocalTensor<float> ksq0 = ksq[0];
    LocalTensor<float> ksq1 = ksq[kSplitKV];

    Mul(qsq0[0], qf0[kSplitD2], qB1_0, 64, kH, bpG);
    Mul(qsq1[0], qf1[kSplitD2], qB1_1, 64, kH, bpG);
    Mul(qf0[kSplitD2], qf0[kSplitD2], qA2_0, 64, kH, bpG);
    Mul(qf1[kSplitD2], qf1[kSplitD2], qA2_1, 64, kH, bpG);
    Mul(tQ0[kSplitD2], qf0[0], qB2_0, 64, kH, bpG);
    Mul(tQ1[kSplitD2], qf1[0], qB2_1, 64, kH, bpG);
    Mul(qf0[0], qf0[0], qA1_0, 64, kH, bpG);
    Mul(qf1[0], qf1[0], qA1_1, 64, kH, bpG);
    Sub(qf0[0], qf0[0], qsq0[0], 64, kH, bpHead);
    Sub(qf1[0], qf1[0], qsq1[0], 64, kH, bpHead);
    Add(qf0[kSplitD2], qf0[kSplitD2], tQ0[kSplitD2], 64, kH, bpHead);
    Add(qf1[kSplitD2], qf1[kSplitD2], tQ1[kSplitD2], 64, kH, bpHead);

    Mul(ksq0[0], kf0[kSplitD2], kB1_0, 64, kKVH, bpG);
    Mul(ksq1[0], kf1[kSplitD2], kB1_1, 64, kKVH, bpG);
    Mul(kf0[kSplitD2], kf0[kSplitD2], kA2_0, 64, kKVH, bpG);
    Mul(kf1[kSplitD2], kf1[kSplitD2], kA2_1, 64, kKVH, bpG);
    Mul(qsq0[kSplitD2], kf0[0], kB2_0, 64, kKVH, bpG);
    Mul(qsq1[kSplitD2], kf1[0], kB2_1, 64, kKVH, bpG);
    Mul(kf0[0], kf0[0], kA1_0, 64, kKVH, bpG);
    Mul(kf1[0], kf1[0], kA1_1, 64, kKVH, bpG);
    Sub(kf0[0], kf0[0], ksq0[0], 64, kKVH, bpHead);
    Sub(kf1[0], kf1[0], ksq1[0], 64, kKVH, bpHead);
    Add(kf0[kSplitD2], kf0[kSplitD2], qsq0[kSplitD2], 64, kKVH, bpHead);
    Add(kf1[kSplitD2], kf1[kSplitD2], qsq1[kSplitD2], 64, kKVH, bpHead);

    // q: fp32 → bf16（RINT，保留原 bf16 落盘舍入）→ fp32 × q_scale → half
    LocalTensor<bfloat16_t> qBf = qHalf.ReinterpretCast<bfloat16_t>();
    // k: fp32 → bf16（RINT 往返）→ × k_inv → half → clamp → int8；v 同理
    LocalTensor<bfloat16_t> outK = kh.ReinterpretCast<bfloat16_t>();
    LocalTensor<float> vf = tempQ;
    Cast(qBf, qf, RoundMode::CAST_RINT, 2 * kSplitQ);
    Cast(outK, kf, RoundMode::CAST_RINT, 2 * kSplitKV);
    Cast(vf, inV, RoundMode::CAST_NONE, 2 * kSplitKV);
    Cast(qf, qBf, RoundMode::CAST_NONE, 2 * kSplitQ);
    Cast(kf, outK, RoundMode::CAST_NONE, 2 * kSplitKV);
    Mul(kf, kf, kInvL, 2 * kSplitKV);
    Mul(vf, vf, vInvL, 2 * kSplitKV);
    Mul(qf[0], qf[0], qScaleF, kSplitQ);
    Mul(qf[kSplitQ], qf[kSplitQ], qScaleF, kSplitQ);
    Cast(qHalf, qf, RoundMode::CAST_RINT, 2 * kSplitQ);
    Cast(kh, kf, RoundMode::CAST_RINT, 2 * kSplitKV);
    Cast(vh, vf, RoundMode::CAST_RINT, 2 * kSplitKV);
    Maxs(kh, kh, static_cast<half>(-127.0f), 2 * kSplitKV);
    Maxs(vh, vh, static_cast<half>(-127.0f), 2 * kSplitKV);
    Mins(kh, kh, static_cast<half>(127.0f), 2 * kSplitKV);
    Mins(vh, vh, static_cast<half>(127.0f), 2 * kSplitKV);
    Cast(kI8, kh, RoundMode::CAST_RINT, 2 * kSplitKV);
    Cast(vI8, vh, RoundMode::CAST_RINT, 2 * kSplitKV);
}
__aicore__ inline void split_store_tile(
    const LocalTensor<int64_t> &slotsL,
    const GlobalTensor<int8_t> &kCacheGm, const GlobalTensor<int8_t> &vCacheGm,
    const GlobalTensor<half> &qStageBaseGm,
    const LocalTensor<half> &qHalf, const LocalTensor<int8_t> &kI8,
    const LocalTensor<int8_t> &vI8,
    int32_t it, int32_t t, int32_t blk, int32_t gq, int32_t chunkQ,
    int32_t rowsPerGroup, int32_t perIter, int64_t qStageElems, int32_t mChunk)
{
    for (int32_t r = 0; r < 2; ++r) {
        const int64_t slot = slotsL.GetValue(it * rowsPerGroup + 2 * t + r);
        if (slot >= 0) {
            DataCopy(kCacheGm[slot * kSplitKV], kI8[r * kSplitKV], kSplitKV);
            DataCopy(vCacheGm[slot * kSplitKV], vI8[r * kSplitKV], kSplitKV);
        }
        const int32_t rg = 2 * t + r;
        const int32_t j = rg / gq;
        const int32_t jq = rg - j * gq;
        const int32_t c = jq / chunkQ;
        const int32_t jql = jq - c * chunkQ;
        const int64_t qbase =
            static_cast<int64_t>(blk) * 4 * perIter +
            static_cast<int64_t>(it & 3) * perIter +
            static_cast<int64_t>(c) * qStageElems +
            static_cast<int64_t>(jql * kRows + j * kHeads) * kD;
        DataCopyParams qWr;
        qWr.blockCount = static_cast<uint16_t>(kKVH);
        qWr.blockLen = static_cast<uint16_t>(kHeads * kD * sizeof(half) / 32);
        qWr.srcStride = 0;
        qWr.dstStride =
            static_cast<uint16_t>((mChunk * kD - kHeads * kD) * sizeof(half) / 32);
        DataCopy(qStageBaseGm[qbase], qHalf[r * kSplitQ], qWr);
    }
}
}  // namespace

struct GrpAttnScalars {
    uint32_t groups, bls, blocks, rows, gq, chunks, chunkQ, mChunk, mmBatch,
        qkStage, pvStage, qkWsBytes, tmpBytes, wsPerBlock, wsPerIter, wsP, wsV,
        smHeads, maskFromGm, outBs;
    float scale;
};

extern "C" __global__ __aicore__ void split_attn_qk_pv(
    GM_ADDR qkv, GM_ADDR k, GM_ADDR v, GM_ADDR slots, GM_ADDR grp, GM_ADDR plens,
    GM_ADDR lens, GM_ADDR q_scale, GM_ADDR v_scale, GM_ADDR mask, GM_ADDR v_scale_rep,
    GM_ADDR sin, GM_ADDR cos, GM_ADDR q_weight, GM_ADDR k_weight, GM_ADDR row_slots,
    GM_ADDR k_inv, GM_ADDR v_inv, GM_ADDR s, GM_ADDR o, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    // MIX 1:2：20 AIC + 40 AIV；每个 block 的两个 AIV 子核把各阶段 AIV 工作
    // （q staging jql、K/V gather token chunk、softmax head 组、Asm jql）按奇偶拆分，
    // AIC 与两子核用 mode-2 旗标（两 AIV 同置一 id → AIC wait 等齐；AIC 置一次 → 两 AIV 同收）。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const uint32_t dbg = (reinterpret_cast<__gm__ const GrpAttnQkPvTilingData *>(tiling)->qkStage >> 8) & 0xF;
    if (dbg == 8) {
        return;  // 调试：仅测 kernel 启动 + tiling 读地板
    }
    REGISTER_TILING_DEFAULT(GrpAttnQkPvTilingData);
    // 直接按需从 GM tiling 读标量 + 把 GM 里的 cube blob 指针传给 mm.Init，
    // 省去 GET_TILING_DATA 整块 596B 的逐字拷贝（AIC 上实测 ~6us/层）。
    GrpAttnScalars tilingData;
    {
        const __gm__ uint32_t *tp = reinterpret_cast<const __gm__ uint32_t *>(tiling);
        tilingData.groups = tp[0];
        tilingData.bls = tp[1];
        tilingData.blocks = tp[2];
        tilingData.rows = tp[3];
        tilingData.gq = tp[4];
        tilingData.chunks = tp[5];
        tilingData.chunkQ = tp[6];
        tilingData.mChunk = tp[7];
        tilingData.mmBatch = tp[8];
        tilingData.qkStage = tp[9];
        tilingData.pvStage = tp[10];
        tilingData.qkWsBytes = tp[11];
        tilingData.tmpBytes = tp[12];
        tilingData.wsPerBlock = tp[13];
        tilingData.wsPerIter = tp[14];
        tilingData.wsP = tp[15];
        tilingData.wsV = tp[16];
        tilingData.smHeads = tp[17];
        tilingData.maskFromGm = tp[18];
        tilingData.outBs = tp[19];
        const uint32_t sb = tp[20];
        tilingData.scale = *reinterpret_cast<const float *>(&sb);
    }
    const uint64_t taddr = reinterpret_cast<uint64_t>(tiling);
    TPipe pipe;

    // ===================== Phase S: 融合 SplitQkvNormRopeKv =====================
    // 每 block 处理自己的组（g = blk + it*blocks），组内 4*gq 行按 2 行 tile 在
    // 两个 AIV 子核间按 tile 奇偶均分；写 K/V int8 cache，并把 Q（bf16 舍入后
    // ×q_scale→half）直接写进 Phase A 的 qStage 布局（省 q_out 往返与 q staging）。
    // 完成后 AIV 间 SyncAll，再进入 Phase A（K gather 需读到本块刚写的 K/V）。
    if (g_coreType != AIC) {
        const int32_t groups = static_cast<int32_t>(tilingData.groups);
        const int32_t bls = static_cast<int32_t>(tilingData.bls);
        const int32_t gq = (tilingData.gq == 0) ? 1 : static_cast<int32_t>(tilingData.gq);
        const int32_t chunkQ = (tilingData.chunkQ == 0)
                                   ? ((gq == 1) ? 1 : ((gq > 4) ? 4 : gq))
                                   : static_cast<int32_t>(tilingData.chunkQ);
        const int32_t chunks = (tilingData.chunks == 0)
                                   ? ((gq == 1) ? 1 : ((gq + chunkQ - 1) / chunkQ))
                                   : static_cast<int32_t>(tilingData.chunks);
        const int32_t mChunk = (tilingData.mChunk == 0)
                                   ? ((gq == 1) ? kMP : (chunkQ * kRows))
                                   : static_cast<int32_t>(tilingData.mChunk);
        const int32_t blocks = static_cast<int32_t>(GetBlockNum());
        const int32_t sub = static_cast<int32_t>(GetSubBlockIdx());
        const int32_t blk = static_cast<int32_t>(GetBlockIdx()) >> 1;
        const int32_t iters = (groups + blocks - 1) / blocks;
        const int32_t myTiles = gq;  // 每组 2*gq 个 2 行 tile，按奇偶均分给两子核
        int32_t totalTasks = iters * myTiles;
        const int32_t rowsPerGroup = 4 * gq;
        const int64_t qStageElems = static_cast<int64_t>(kKVH) * mChunk * kD;
        const int64_t kTileElems = static_cast<int64_t>(bls) * kQkvW;
        const int64_t perIter = static_cast<int64_t>(chunks) * qStageElems + kTileElems;

        GlobalTensor<bfloat16_t> qkvGm, sinGm, cosGm, qwGm, kwGm;
        GlobalTensor<int8_t> kCacheGm, vCacheGm;
        GlobalTensor<int64_t> rowSlotsGm;
        GlobalTensor<float> kInvGm, vInvGm, qScaleGm;
        GlobalTensor<half> qStageBaseGm;
        qkvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qkv));
        sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(sin));
        cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(cos));
        qwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q_weight));
        kwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k_weight));
        kCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(k));
        vCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(v));
        rowSlotsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(row_slots));
        kInvGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(k_inv));
        vInvGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(v_inv));
        qScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(q_scale));
        qStageBaseGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(workspace));

        TBuf<TPosition::VECCALC> sBuf;
        const int32_t inQBytes = 2 * kSplitQ * static_cast<int32_t>(sizeof(bfloat16_t));
        const int32_t inKVBytes = 2 * kSplitKV * static_cast<int32_t>(sizeof(bfloat16_t));
        const int32_t sinBytes = 2 * kD * static_cast<int32_t>(sizeof(bfloat16_t));
        const int32_t qHalfBytes = 2 * kSplitQ * static_cast<int32_t>(sizeof(half));
        const int32_t kI8Bytes = 2 * kSplitKV;
        const int32_t qfBytes = 2 * kSplitQ * static_cast<int32_t>(sizeof(float));
        const int32_t kfBytes = 2 * kSplitKV * static_cast<int32_t>(sizeof(float));
        const int32_t halfLBytes = kSplitQ * static_cast<int32_t>(sizeof(float));
        const int32_t halfKBytes = kSplitKV * static_cast<int32_t>(sizeof(float));
        const int32_t redBytes = 1024 * static_cast<int32_t>(sizeof(float));
        const int32_t rstdBytes = 512 * static_cast<int32_t>(sizeof(float));
        const int32_t gammaBytes = kD * static_cast<int32_t>(sizeof(float));
        const int32_t wBytes = kD * static_cast<int32_t>(sizeof(bfloat16_t));
        const int32_t sincosFBytes = 2 * kD * static_cast<int32_t>(sizeof(float));
        const int32_t coefBytes = 2 * 512 * static_cast<int32_t>(sizeof(float));
        const int32_t invBytes = 2 * kSplitKV * static_cast<int32_t>(sizeof(float));
        const int32_t khBytes = 2 * kSplitKV * static_cast<int32_t>(sizeof(half));
        const int32_t slotsBytes = 256 * static_cast<int32_t>(sizeof(int64_t));
        const int32_t qScaleBytes = kSplitQ * static_cast<int32_t>(sizeof(float));
        int32_t off = 0;
        const int32_t offInQ0 = off; off += inQBytes;
        const int32_t offInQ1 = off; off += inQBytes;
        const int32_t offInK0 = off; off += inKVBytes;
        const int32_t offInK1 = off; off += inKVBytes;
        const int32_t offInV0 = off; off += inKVBytes;
        const int32_t offInV1 = off; off += inKVBytes;
        const int32_t offSin0 = off; off += sinBytes;
        const int32_t offSin1 = off; off += sinBytes;
        const int32_t offCos0 = off; off += sinBytes;
        const int32_t offCos1 = off; off += sinBytes;
        const int32_t offQHalf0 = off; off += qHalfBytes;
        const int32_t offQHalf1 = off; off += qHalfBytes;
        const int32_t offKI80 = off; off += kI8Bytes;
        const int32_t offKI81 = off; off += kI8Bytes;
        const int32_t offVI80 = off; off += kI8Bytes;
        const int32_t offVI81 = off; off += kI8Bytes;
        const int32_t offQf = off; off += qfBytes;
        const int32_t offKf = off; off += kfBytes;
        const int32_t offQsq = off; off += qfBytes;
        const int32_t offKsq = off; off += kfBytes;
        const int32_t offTempQ = off; off += qfBytes;
        const int32_t offHalfL = off; off += halfLBytes;
        const int32_t offHalfK = off; off += halfKBytes;
        const int32_t offRed = off; off += redBytes;
        const int32_t offRstd = off; off += rstdBytes;
        const int32_t offQw = off; off += wBytes;
        const int32_t offKw = off; off += wBytes;
        const int32_t offQGamma = off; off += gammaBytes;
        const int32_t offKGamma = off; off += gammaBytes;
        const int32_t offSinF = off; off += sincosFBytes;
        const int32_t offCosF = off; off += sincosFBytes;
        const int32_t offCoef = off; off += coefBytes;
        const int32_t offKInv = off; off += invBytes;
        const int32_t offVInv = off; off += invBytes;
        const int32_t offKh = off; off += khBytes;
        const int32_t offVh = off; off += khBytes;
        const int32_t offSlots = off; off += slotsBytes;
        const int32_t offQScale = off; off += qScaleBytes;
        pipe.InitBuffer(sBuf, off);

        LocalTensor<bfloat16_t> inQ0 = sBuf.Get<bfloat16_t>()[offInQ0 >> 1];
        LocalTensor<bfloat16_t> inQ1 = sBuf.Get<bfloat16_t>()[offInQ1 >> 1];
        LocalTensor<bfloat16_t> inK0 = sBuf.Get<bfloat16_t>()[offInK0 >> 1];
        LocalTensor<bfloat16_t> inK1 = sBuf.Get<bfloat16_t>()[offInK1 >> 1];
        LocalTensor<bfloat16_t> inV0 = sBuf.Get<bfloat16_t>()[offInV0 >> 1];
        LocalTensor<bfloat16_t> inV1 = sBuf.Get<bfloat16_t>()[offInV1 >> 1];
        LocalTensor<bfloat16_t> sin0 = sBuf.Get<bfloat16_t>()[offSin0 >> 1];
        LocalTensor<bfloat16_t> sin1 = sBuf.Get<bfloat16_t>()[offSin1 >> 1];
        LocalTensor<bfloat16_t> cos0 = sBuf.Get<bfloat16_t>()[offCos0 >> 1];
        LocalTensor<bfloat16_t> cos1 = sBuf.Get<bfloat16_t>()[offCos1 >> 1];
        LocalTensor<half> qHalf0 = sBuf.Get<half>()[offQHalf0 >> 1];
        LocalTensor<half> qHalf1 = sBuf.Get<half>()[offQHalf1 >> 1];
        LocalTensor<int8_t> kI80 = sBuf.Get<int8_t>()[offKI80];
        LocalTensor<int8_t> kI81 = sBuf.Get<int8_t>()[offKI81];
        LocalTensor<int8_t> vI80 = sBuf.Get<int8_t>()[offVI80];
        LocalTensor<int8_t> vI81 = sBuf.Get<int8_t>()[offVI81];
        LocalTensor<float> qf = sBuf.Get<float>()[offQf >> 2];
        LocalTensor<float> kf = sBuf.Get<float>()[offKf >> 2];
        LocalTensor<float> qsq = sBuf.Get<float>()[offQsq >> 2];
        LocalTensor<float> ksq = sBuf.Get<float>()[offKsq >> 2];
        LocalTensor<float> tempQ = sBuf.Get<float>()[offTempQ >> 2];
        LocalTensor<float> halfL = sBuf.Get<float>()[offHalfL >> 2];
        LocalTensor<float> halfK = sBuf.Get<float>()[offHalfK >> 2];
        LocalTensor<float> red = sBuf.Get<float>()[offRed >> 2];
        LocalTensor<float> rstdBrcb = sBuf.Get<float>()[offRstd >> 2];
        LocalTensor<bfloat16_t> qwBf = sBuf.Get<bfloat16_t>()[offQw >> 1];
        LocalTensor<bfloat16_t> kwBf = sBuf.Get<bfloat16_t>()[offKw >> 1];
        LocalTensor<float> qGammaF = sBuf.Get<float>()[offQGamma >> 2];
        LocalTensor<float> kGammaF = sBuf.Get<float>()[offKGamma >> 2];
        LocalTensor<float> sinF = sBuf.Get<float>()[offSinF >> 2];
        LocalTensor<float> cosF = sBuf.Get<float>()[offCosF >> 2];
        LocalTensor<float> coef = sBuf.Get<float>()[offCoef >> 2];
        LocalTensor<float> kInvL = sBuf.Get<float>()[offKInv >> 2];
        LocalTensor<float> vInvL = sBuf.Get<float>()[offVInv >> 2];
        LocalTensor<half> kh = sBuf.Get<half>()[offKh >> 1];
        LocalTensor<half> vh = sBuf.Get<half>()[offVh >> 1];
        LocalTensor<int64_t> slotsL = sBuf.Get<int64_t>()[offSlots >> 3];
        LocalTensor<float> qScaleF = sBuf.Get<float>()[offQScale >> 2];

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        if (dbg == 2 || dbg == 3) {
            totalTasks = 0;
        }
        // 所有初始 MTE2（常数 + row_slots + 首 tile）一次性下发后统一等待，
        // 把三段串行 DMA 延迟合并为一段。
        DataCopy(qwBf, qwGm[0], kD);
        DataCopy(kwBf, kwGm[0], kD);
        DataCopy(kInvL, kInvGm[0], kSplitKV);
        DataCopy(kInvL[kSplitKV], kInvGm[0], kSplitKV);
        DataCopy(vInvL, vInvGm[0], kSplitKV);
        DataCopy(vInvL[kSplitKV], vInvGm[0], kSplitKV);
        DataCopy(qScaleF, qScaleGm[0], kSplitQ);
        // 本块各组的 row_slots 预载进 UB（每块最多 2 组 × 4*gq 个 int64）
        for (int32_t it = 0; it < iters; ++it) {
            const int32_t g = blk + it * blocks;
            if (g >= groups) {
                continue;
            }
            DataCopyExtParams ext{1, static_cast<uint32_t>(rowsPerGroup * sizeof(int64_t)),
                                  0, 0, 0};
            DataCopyPadExtParams<int64_t> pad{false, 0, 0, 0};
            DataCopyPad(slotsL[it * rowsPerGroup],
                        rowSlotsGm[static_cast<int64_t>(g) * rowsPerGroup], ext, pad);
        }
        if (totalTasks > 0 && blk < groups) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            split_load_tile(qkvGm, sinGm, cosGm, blk * rowsPerGroup + 2 * sub,
                            inQ0, inK0, inV0, sin0, cos0);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        Cast(qGammaF, qwBf, RoundMode::CAST_NONE, kD);
        Cast(kGammaF, kwBf, RoundMode::CAST_NONE, kD);
        Duplicate(red, 1.0f, 64);
        if (totalTasks > 0 && blk < groups) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        int32_t prevIt = 0, prevT = 0;
        bool prevActive = false, prevA = false;
        for (int32_t k = 0; k < totalTasks; ++k) {
            const int32_t it = k / myTiles;
            const int32_t tl = k - it * myTiles;
            const int32_t t = sub + 2 * tl;
            const int32_t g = blk + it * blocks;
            const bool active = g < groups;
            const bool curA = ((k & 1) == 0);
            const event_t evP = curA ? EVENT_ID0 : EVENT_ID1;
            const event_t evQ = curA ? EVENT_ID1 : EVENT_ID0;
            if (k + 1 < totalTasks) {
                const int32_t itN = (k + 1) / myTiles;
                const int32_t tlN = (k + 1) - itN * myTiles;
                const int32_t tN = sub + 2 * tlN;
                const int32_t gN = blk + itN * blocks;
                if (gN < groups) {
                    WaitFlag<HardEvent::V_MTE2>(evQ);
                    if (curA) {
                        split_load_tile(qkvGm, sinGm, cosGm, gN * rowsPerGroup + 2 * tN,
                                        inQ1, inK1, inV1, sin1, cos1);
                    } else {
                        split_load_tile(qkvGm, sinGm, cosGm, gN * rowsPerGroup + 2 * tN,
                                        inQ0, inK0, inV0, sin0, cos0);
                    }
                    SetFlag<HardEvent::MTE2_V>(evQ);
                }
            }
            if (active) {
                LocalTensor<bfloat16_t> inQ = curA ? inQ0 : inQ1;
                LocalTensor<bfloat16_t> inK = curA ? inK0 : inK1;
                LocalTensor<bfloat16_t> inV = curA ? inV0 : inV1;
                LocalTensor<bfloat16_t> sinBf = curA ? sin0 : sin1;
                LocalTensor<bfloat16_t> cosBf = curA ? cos0 : cos1;
                LocalTensor<half> qHalf = curA ? qHalf0 : qHalf1;
                LocalTensor<int8_t> kI8 = curA ? kI80 : kI81;
                LocalTensor<int8_t> vI8 = curA ? vI80 : vI81;
                WaitFlag<HardEvent::MTE2_V>(evP);
                WaitFlag<HardEvent::MTE3_V>(evP);
                split_two_rows(inQ, inK, inV, sinBf, cosBf, qScaleF, qGammaF, kGammaF,
                               kInvL, vInvL, qHalf, kI8, vI8, qf, kf, qsq, ksq, tempQ,
                               halfL, halfK, red, rstdBrcb, kh, vh, sinF, cosF, coef);
                SetFlag<HardEvent::V_MTE2>(evP);
                SetFlag<HardEvent::V_MTE3>(evP);
            }
            // 写回上一拍 tile：本拍 tile 向量指令已下发，避免标量在 V_MTE3 上
            // 等待当前 tile 向量链完成而让向量流水空转（软件流水）。
            if (prevActive) {
                const event_t evPrev = prevA ? EVENT_ID0 : EVENT_ID1;
                LocalTensor<half> qHalfP = prevA ? qHalf0 : qHalf1;
                LocalTensor<int8_t> kI8P = prevA ? kI80 : kI81;
                LocalTensor<int8_t> vI8P = prevA ? vI80 : vI81;
                WaitFlag<HardEvent::V_MTE3>(evPrev);
                split_store_tile(slotsL, kCacheGm, vCacheGm, qStageBaseGm,
                                 qHalfP, kI8P, vI8P, prevIt, prevT, blk, gq, chunkQ,
                                 rowsPerGroup, perIter, qStageElems, mChunk);
                SetFlag<HardEvent::MTE3_V>(evPrev);
            }
            prevIt = it; prevT = t; prevActive = active; prevA = curA;
        }
        if (prevActive) {
            const event_t evPrev = prevA ? EVENT_ID0 : EVENT_ID1;
            LocalTensor<half> qHalfP = prevA ? qHalf0 : qHalf1;
            LocalTensor<int8_t> kI8P = prevA ? kI80 : kI81;
            LocalTensor<int8_t> vI8P = prevA ? vI80 : vI81;
            WaitFlag<HardEvent::V_MTE3>(evPrev);
            split_store_tile(slotsL, kCacheGm, vCacheGm, qStageBaseGm,
                             qHalfP, kI8P, vI8P, prevIt, prevT, blk, gq, chunkQ,
                             rowsPerGroup, perIter, qStageElems, mChunk);
            SetFlag<HardEvent::MTE3_V>(evPrev);
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        // gq==1：cube M=16 补齐行（8..15）清零（原 Phase A 逻辑前移，避免覆盖 q）
        if (gq == 1 && sub == 0) {
            LocalTensor<half> zeroHalf = qHalf0;
            Duplicate(zeroHalf, static_cast<half>(0.0f), (kMP - kRows) * kD);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            for (int32_t it = 0; it < iters; ++it) {
                const int32_t g = blk + it * blocks;
                if (g >= groups) {
                    continue;
                }
                const int64_t sbase = static_cast<int64_t>(blk) * 4 * perIter +
                                      static_cast<int64_t>(it & 3) * perIter;
                for (int32_t h = 0; h < kKVH; ++h) {
                    DataCopy(qStageBaseGm[sbase + static_cast<int64_t>(h) * mChunk * kD +
                                          static_cast<int64_t>(kRows) * kD],
                             zeroHalf, (kMP - kRows) * kD);
                }
            }
        }
        if (dbg != 1 && dbg != 4) {
            // AIV 间同步（本块两子核的 K/V cache 写入互相可见后才能 K gather）：
            // 用 AIC 作中继（flag 8: 两 AIV→AIC，flag 9: AIC→两 AIV）。这里只发 8
            // 不等 9：Phase A 先 gather 前缀槽（旧 cache，无依赖），等 9 推迟到首个
            // 后缀 chunk 前，把握手延迟藏在前缀 gather 里。
            CrossCoreSetFlag<0x2, PIPE_MTE3>(8);
        }
        if (dbg != 2) {
            // 等 Phase S 的 MTE3 读完 UB 后再 Reset 复用 UB（flag8 已随 MTE3 排空发出）
            PipeBarrier<PIPE_ALL>();
            pipe.Reset();
        }
    }
    {
        // ===================== Phase A: QK =====================


    const int32_t groups = static_cast<int32_t>(tilingData.groups);
    const int32_t bls = static_cast<int32_t>(tilingData.bls);
    const int32_t gq = (tilingData.gq == 0) ? 1 : static_cast<int32_t>(tilingData.gq);
    const int32_t chunkQ = (tilingData.chunkQ == 0)
                               ? ((gq == 1) ? 1 : ((gq > 4) ? 4 : gq))
                               : static_cast<int32_t>(tilingData.chunkQ);
    const int32_t chunks = (tilingData.chunks == 0)
                               ? ((gq == 1) ? 1 : ((gq + chunkQ - 1) / chunkQ))
                               : static_cast<int32_t>(tilingData.chunks);
    const int32_t mChunk = (tilingData.mChunk == 0)
                               ? ((gq == 1) ? kMP : (chunkQ * kRows))
                               : static_cast<int32_t>(tilingData.mChunk);
    const int32_t bp = bls - kBW * kSM;
    const int32_t blocks = static_cast<int32_t>(GetBlockNum());
    const int32_t sub = (g_coreType == AIC) ? 0 : static_cast<int32_t>(GetSubBlockIdx());
    const int32_t blk = (g_coreType == AIC) ? static_cast<int32_t>(GetBlockIdx())
                                            : (static_cast<int32_t>(GetBlockIdx()) >> 1);
    const uint32_t stage = tilingData.qkStage;

    GlobalTensor<int8_t> kGm;
    GlobalTensor<int32_t> slotsGm;
    GlobalTensor<int32_t> grpGm;
    GlobalTensor<int32_t> plenGm;
    GlobalTensor<int32_t> lensGm;
    GlobalTensor<float> sGm;
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(k));
    slotsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(slots));
    grpGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(grp));
    plenGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(plens));
    lensGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(lens));
    sGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(s));

    const int64_t qStageElems = static_cast<int64_t>(kKVH) * mChunk * kD;
    const int64_t kTileElems = static_cast<int64_t>(bls) * kQkvW;
    const int64_t perIter = static_cast<int64_t>(chunks) * qStageElems + kTileElems;
    __gm__ half *wsBase = reinterpret_cast<__gm__ half *>(workspace);
    GlobalTensor<half> qStageGm;
    GlobalTensor<half> kTileGm;

    MatmulImpl<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, kQkBatchCfg> mm;
    AscendC::tiling::TCubeTiling *cubeTiling =
        reinterpret_cast<AscendC::tiling::TCubeTiling *>(taddr + 84);
    if (g_coreType == AIC) {
        if (stage & 4) {
            mm.SetSubBlockIdx(0);
            mm.Init(cubeTiling, &pipe);
        }
        if (dbg != 1 && dbg != 4) {
            CrossCoreWaitFlag(8);
            CrossCoreSetFlag<0x2, PIPE_FIX>(9);
        }
    }

    TBuf<TPosition::VECCALC> aBuf;
    const int32_t rows = static_cast<int32_t>(tilingData.rows);
    const bool useMeta = (groups <= kMaxG) && (rows <= kMaxRows) && (rows > 0);
    // 手动事件 ID 必须从 TPipe 事件池分配：TQue 内部也用 AllocEventID，
    // 直接用 EVENT_ID0 会与其冲突（上一轮 FreeTensor 留下的陈旧标志导致
    // q staging 的 MTE3/V 同步失效）。
    TEventID evVM = 0, evM3V = 0, evM2V = 0, evVM3 = 0;
    // K gather 双缓冲手工事件（第 2 槽；第 1 槽复用 evVM/evM2V/evVM3/evM3V）
    TEventID evVM_b = 0, evM3V_b = 0, evM2V_b = 0, evVM3_b = 0;
    const int32_t plenSlots = (groups + 7) & ~7;
    const int32_t grpSlots = (groups * kBW + 7) & ~7;
    const int32_t lensSlots = (rows + 7) & ~7;
    const int32_t metaInts = plenSlots + grpSlots + lensSlots;
    LocalTensor<int32_t> plensL, grpL, lensL;
    LocalTensor<int32_t> aSlot;
    LocalTensor<int8_t> aKIn0, aKIn1;
    LocalTensor<half> aKOut0, aKOut1;
    if (g_coreType != AIC) {
        // metaBuf 必须放最前（UB 偏移 0）：Phase B pipe.Reset() 后同位置复用，
        // 免去 Phase B 再次从 GM 载入 plens/grp/lens。
        // 单一大 TBuf 合并所有固定缓冲（减少 InitBuffer 次数，省 prologue ~us 级）
        const int32_t metaBytes = ((metaInts * 4 + 31) / 32) * 32;
        const int32_t slotBytes = ((bls * 4 + 31) / 32) * 32;
        const int32_t offSlot = metaBytes;
        // K gather 双缓冲并入 aBuf（手工事件驱动，去掉 kInQ/kOutQ 两个 TQue 的
        // InitBuffer 与逐 chunk Alloc/EnQue/DeQue/Free 开销）。
        const int32_t kInBytes = ((kChunk * kQkvW + 31) / 32) * 32;
        const int32_t kOutBytes = ((kChunk * kQkvW * 2 + 31) / 32) * 32;
        const int32_t offKIn0 = offSlot + slotBytes;
        const int32_t offKIn1 = offKIn0 + kInBytes;
        const int32_t offKOut0 = offKIn1 + kInBytes;
        const int32_t offKOut1 = offKOut0 + kOutBytes;
        pipe.InitBuffer(aBuf, offKOut1 + kOutBytes);
        LocalTensor<int32_t> aMeta = aBuf.Get<int32_t>()[0];
        aSlot = aBuf.Get<int32_t>()[offSlot >> 2];
        aKIn0 = aBuf.Get<int8_t>()[offKIn0];
        aKIn1 = aBuf.Get<int8_t>()[offKIn1];
        aKOut0 = aBuf.Get<half>()[offKOut0 >> 1];
        aKOut1 = aBuf.Get<half>()[offKOut1 >> 1];
        // plens/grp/lens 一次 MTE2 预载进 UB：逐组标量读 GM 延迟高，
        // 每组 9 次 GetValue 实测占 QK 层耗 ~14us；预载后标量读 UB。
        if (useMeta) {
            LocalTensor<int32_t> meta = aMeta;
            plensL = meta[0];
            grpL = meta[plenSlots];
            lensL = meta[plenSlots + grpSlots];
            if ((groups & 7) == 0 && (rows & 7) == 0) {
                DataCopy(plensL, plenGm[0], groups);
                DataCopy(grpL, grpGm[0], groups * kBW);
                DataCopy(lensL, lensGm[0], rows);
            } else {
                DataCopyExtParams extP{1, static_cast<uint32_t>(groups * sizeof(int32_t)), 0, 0, 0};
                DataCopyExtParams extG{1, static_cast<uint32_t>(groups * kBW * sizeof(int32_t)), 0, 0, 0};
                DataCopyExtParams extL{1, static_cast<uint32_t>(rows * sizeof(int32_t)), 0, 0, 0};
                DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
                DataCopyPad(plensL, plenGm[0], extP, pad);
                DataCopyPad(grpL, grpGm[0], extG, pad);
                DataCopyPad(lensL, lensGm[0], extL, pad);
            }
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        }
        evVM = pipe.AllocEventID<HardEvent::V_MTE2>();
        evM3V = pipe.AllocEventID<HardEvent::MTE3_V>();
        evM2V = pipe.AllocEventID<HardEvent::MTE2_V>();
        evVM3 = pipe.AllocEventID<HardEvent::V_MTE3>();
        evVM_b = pipe.AllocEventID<HardEvent::V_MTE2>();
        evM3V_b = pipe.AllocEventID<HardEvent::MTE3_V>();
        evM2V_b = pipe.AllocEventID<HardEvent::MTE2_V>();
        evVM3_b = pipe.AllocEventID<HardEvent::V_MTE3>();
    }
    const int32_t iters = (groups + blocks - 1) / blocks;
    bool splitSynced = false;
    for (int32_t it = 0; it < iters; ++it) {
        const int32_t g = blk + it * blocks;
        const bool active = (g < groups);
        const int32_t slot = it & 3;
        qStageGm.SetGlobalBuffer(wsBase + static_cast<int64_t>(blk) * 4 * perIter +
                                 static_cast<int64_t>(slot) * perIter);
        kTileGm.SetGlobalBuffer(wsBase + static_cast<int64_t>(blk) * 4 * perIter +
                                static_cast<int64_t>(slot) * perIter +
                                static_cast<int64_t>(chunks) * qStageElems);
        int32_t nEnd = bls;
        int32_t rowIn[kBW];
        for (int32_t j = 0; j < kBW; ++j) {
            rowIn[j] = 0;
        }
        int32_t sufTot = 0;
        if (active) {
            const bool useUbMeta = useMeta && (g_coreType != AIC);
            const int32_t p = useUbMeta ? plensL.GetValue(g) : plenGm.GetValue(g);
            const int32_t nPre = (p < bp) ? p : bp;
            sufTot = 0;
            for (int32_t j = 0; j < kBW; ++j) {
                const int32_t r =
                    useUbMeta ? grpL.GetValue(g * kBW + j) : grpGm.GetValue(g * kBW + j);
                rowIn[j] = r;
                if (r >= 0) {
                    const int32_t li = r * gq + (gq - 1);
                    const int32_t lv = useUbMeta ? lensL.GetValue(li) : lensGm.GetValue(li);
                    int32_t s = lv - p;
                    if (s < 0) {
                        s = 0;
                    }
                    if (s > kSM) {
                        s = kSM;
                    }
                    sufTot += s;
                }
            }
            nEnd = sufTot + nPre;
            if (nEnd < 1) {
                nEnd = 1;
            }
            if (nEnd > bls) {
                nEnd = bls;
            }
        }
        if (active && (g_coreType != AIC) && (stage & 2)) {
            // 2) K gather（int8，每 token 1KB）+ int8→half cast 写 staging
            //    手工双缓冲（aBuf 内 2×(in/out) 槽 + 显式事件）：去掉 kInQ/kOutQ
            //    两个 TQue 的 InitBuffer 与逐 chunk Alloc/EnQue/DeQue/Free 开销，
            //    并让下一 chunk 的 MTE2 与当前 chunk 的 Cast/MTE3 重叠。
            constexpr int32_t kTokBlk = kQkvW / 32;
            LocalTensor<int32_t> slotL = aSlot;
            DataCopy(slotL, slotsGm[static_cast<int64_t>(g) * bls], bls);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(evVM);
            SetFlag<HardEvent::V_MTE2>(evVM_b);
            SetFlag<HardEvent::MTE3_V>(evM3V);
            SetFlag<HardEvent::MTE3_V>(evM3V_b);
            int32_t my = 0;
            int32_t prev_t0 = -1;
            int32_t prev_n = 0;
            // 先做纯前缀 chunk（t0 >= splitChunk*kChunk，旧 cache 无依赖），
            // 再做后缀/混合 chunk（首块前等 flag9，确保本步 split 的 K/V 写入可见）。
            const int32_t nChunks = (nEnd + kChunk - 1) / kChunk;
            const int32_t splitChunk = (sufTot + kChunk - 1) / kChunk;
            const int32_t nPreChunks = (splitChunk < nChunks) ? (nChunks - splitChunk) : 0;
            for (int32_t oi = 0; oi < nChunks; ++oi) {
                const int32_t chunkIdx =
                    (oi < nPreChunks) ? (splitChunk + oi) : (oi - nPreChunks);
                if ((chunkIdx & 1) != sub) {
                    continue;
                }
                if (chunkIdx < splitChunk && !splitSynced) {
                    CrossCoreWaitFlag(9);
                    splitSynced = true;
                }
                const int32_t t0 = chunkIdx * kChunk;
                const int32_t n = (nEnd - t0 < kChunk) ? (nEnd - t0) : kChunk;
                const bool s1 = ((my & 1) != 0);
                WaitFlag<HardEvent::V_MTE2>(s1 ? evVM_b : evVM);
                LocalTensor<int8_t> gbuf = s1 ? aKIn1 : aKIn0;
                int32_t c = 0;
                while (c < n) {
                    const int32_t slotK = slotL.GetValue(t0 + c);
                    int32_t d = 1;
                    if (c + 1 < n) {
                        const int32_t d1 = slotL.GetValue(t0 + c + 1) - slotK;
                        // 解码步分配使同一 beam 跨步槽位呈常数步长（= 每步行数，
                        // 如 bs=256 时为 1024）；srcStride 上限 65535 个 32B 块 →
                        // d <= 2048。放宽到 2048 后后缀一次 DataCopy 搬多 token。
                        if (d1 > 0 && d1 <= 2048) {
                            d = d1;
                        }
                    }
                    int32_t runLen = 1;
                    if (d == 1) {
                        while (c + runLen < n && runLen < kChunk &&
                               slotL.GetValue(t0 + c + runLen) == slotK + runLen) {
                            ++runLen;
                        }
                        DataCopy(gbuf[c * kQkvW], kGm[static_cast<int64_t>(slotK) * kQkvW],
                                 runLen * kQkvW);
                    } else {
                        while (c + runLen < n && runLen < 128 &&
                               slotL.GetValue(t0 + c + runLen) == slotK + runLen * d) {
                            ++runLen;
                        }
                        DataCopyParams p;
                        p.blockCount = static_cast<uint16_t>(runLen);
                        p.blockLen = static_cast<uint16_t>(kTokBlk);
                        p.srcStride = static_cast<uint16_t>((d - 1) * kTokBlk);
                        p.dstStride = 0;
                        DataCopy(gbuf[c * kQkvW], kGm[static_cast<int64_t>(slotK) * kQkvW], p);
                    }
                    c += runLen;
                }
                SetFlag<HardEvent::MTE2_V>(s1 ? evM2V_b : evM2V);
                if (prev_t0 >= 0) {
                    const bool p1 = (((my - 1) & 1) != 0);
                    LocalTensor<int8_t> pgb = p1 ? aKIn1 : aKIn0;
                    LocalTensor<half> pkh = p1 ? aKOut1 : aKOut0;
                    WaitFlag<HardEvent::MTE2_V>(p1 ? evM2V_b : evM2V);
                    WaitFlag<HardEvent::MTE3_V>(p1 ? evM3V_b : evM3V);
                    Cast(pkh, pgb, RoundMode::CAST_NONE, prev_n * kQkvW);
                    SetFlag<HardEvent::V_MTE2>(p1 ? evVM_b : evVM);
                    SetFlag<HardEvent::V_MTE3>(p1 ? evVM3_b : evVM3);
                    WaitFlag<HardEvent::V_MTE3>(p1 ? evVM3_b : evVM3);
                    DataCopy(kTileGm[static_cast<int64_t>(prev_t0) * kQkvW], pkh,
                             prev_n * kQkvW);
                    SetFlag<HardEvent::MTE3_V>(p1 ? evM3V_b : evM3V);
                }
                prev_t0 = t0;
                prev_n = n;
                my++;
            }
            if (prev_t0 >= 0) {
                const bool p1 = (((my - 1) & 1) != 0);
                LocalTensor<int8_t> pgb = p1 ? aKIn1 : aKIn0;
                LocalTensor<half> pkh = p1 ? aKOut1 : aKOut0;
                WaitFlag<HardEvent::MTE2_V>(p1 ? evM2V_b : evM2V);
                WaitFlag<HardEvent::MTE3_V>(p1 ? evM3V_b : evM3V);
                Cast(pkh, pgb, RoundMode::CAST_NONE, prev_n * kQkvW);
                SetFlag<HardEvent::V_MTE2>(p1 ? evVM_b : evVM);
                SetFlag<HardEvent::V_MTE3>(p1 ? evVM3_b : evVM3);
                WaitFlag<HardEvent::V_MTE3>(p1 ? evVM3_b : evVM3);
                DataCopy(kTileGm[static_cast<int64_t>(prev_t0) * kQkvW], pkh,
                         prev_n * kQkvW);
                SetFlag<HardEvent::MTE3_V>(p1 ? evM3V_b : evM3V);
            }
            // 清空四槽挂起标志，保持事件状态干净（下一 it 的 q staging 复用同一事件）
            WaitFlag<HardEvent::V_MTE2>(evVM);
            WaitFlag<HardEvent::V_MTE2>(evVM_b);
            WaitFlag<HardEvent::MTE3_V>(evM3V);
            WaitFlag<HardEvent::MTE3_V>(evM3V_b);
        }
        if (active && (g_coreType != AIC) && (stage & 4)) {
            // staging MTE3 写完成后通知同 block 的 AIC（flag id = it）
            CrossCoreSetFlag<0x2, PIPE_MTE3>(static_cast<uint16_t>(it));
        }
        if (active && (g_coreType == AIC) && (stage & 4)) {
            // 直接 cube matmul（无 KFC server/消息开销）：等 AIV staging 完成
            CrossCoreWaitFlag(static_cast<uint16_t>(it));
            const int32_t mmBatch =
                (tilingData.mmBatch == 0) ? 4 : static_cast<int32_t>(tilingData.mmBatch);
            for (int32_t c = 0; c < chunks; ++c) {
                const int64_t gc = static_cast<int64_t>(g) * chunks + c;
                for (int32_t h0 = 0; h0 < kKVH; h0 += mmBatch) {
                    mm.SetTail(mChunk, nEnd, kD);
                    mm.SetTensorA(
                        qStageGm[static_cast<int64_t>(c) * qStageElems +
                                 h0 * mChunk * kD],
                        false);
                    mm.SetTensorB(kTileGm[h0 * kD], true);
                    mm.SetBatchNum(mmBatch, mmBatch);
                    mm.IterateBatch(sGm[(gc * kKVH + h0) * mChunk * bls], false, 0,
                                    false, 0, 0, 0);
                    mm.End();
                }
            }
            // S 写回完成后通知同 block 的 AIV 开始 PV（flag id = 2 + it）
            CrossCoreSetFlag<0x2, PIPE_FIX>(static_cast<uint16_t>(2 + it));
        }
    }
    if (g_coreType != AIC && !splitSynced && dbg != 1 && dbg != 4) {
        // 无后缀 chunk 的路径（如 inactive block / 调试关 K gather）也要消费 flag9
        CrossCoreWaitFlag(9);
    }

    }
    if (g_coreType != AIC) {
        PipeBarrier<PIPE_ALL>();
        TEventID evSync = pipe.AllocEventID<HardEvent::MTE3_S>();
        SetFlag<HardEvent::MTE3_S>(evSync);
        WaitFlag<HardEvent::MTE3_S>(evSync);
    } else {
        PipeBarrier<PIPE_ALL>();
    }
    pipe.Reset();
    {
        // ===================== Phase B: PV =====================


    const int32_t groups = static_cast<int32_t>(tilingData.groups);
    const int32_t bls = static_cast<int32_t>(tilingData.bls);
    const int32_t gq = (tilingData.gq == 0) ? 1 : static_cast<int32_t>(tilingData.gq);
    const int32_t chunkQ = (tilingData.chunkQ == 0)
                               ? ((gq == 1) ? 1 : ((gq > 4) ? 4 : gq))
                               : static_cast<int32_t>(tilingData.chunkQ);
    const int32_t chunks = (tilingData.chunks == 0)
                               ? ((gq == 1) ? 1 : ((gq + chunkQ - 1) / chunkQ))
                               : static_cast<int32_t>(tilingData.chunks);
    const int32_t mChunk = (tilingData.mChunk == 0)
                               ? ((gq == 1) ? kMP : (chunkQ * kRows))
                               : static_cast<int32_t>(tilingData.mChunk);
    const int32_t chunkRows = (gq == 1) ? kRows : mChunk;
    const int32_t maskRowsPerGroup = (gq == 1) ? kRows : (gq * kRows);
    // 每 chunk 一份 P 缓冲（512B 对齐），AIV 写、cube 异步消费
    const int64_t pChunkBytes =
        ((static_cast<int64_t>(kKVH) * mChunk * bls * static_cast<int64_t>(sizeof(half)) + 511) /
         512) * 512;
    const int64_t pChunkElems = pChunkBytes / 2;
    // 前缀区宽度（列）：[0, bp) 是组共享前缀，[bp, bls) 是 BW 个后缀位块。
    const int32_t bp = bls - kBW * kSM;
    const int32_t blocks = static_cast<int32_t>(GetBlockNum());
    const int32_t sub = (g_coreType == AIC) ? 0 : static_cast<int32_t>(GetSubBlockIdx());
    const int32_t blk = (g_coreType == AIC) ? static_cast<int32_t>(GetBlockIdx())
                                            : (static_cast<int32_t>(GetBlockIdx()) >> 1);
    const uint32_t stage = tilingData.pvStage;
    const float scale = tilingData.scale;

    GlobalTensor<float> sGm;
    GlobalTensor<int8_t> vGm;
    GlobalTensor<int32_t> slotsGm;
    GlobalTensor<int32_t> plenGm;
    GlobalTensor<int32_t> lensGm;
    GlobalTensor<int32_t> grpGm;
    GlobalTensor<float> maskGm;
    GlobalTensor<half> oGm;
    sGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(s));
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(v));
    slotsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(slots));
    plenGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(plens));
    lensGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(lens));
    grpGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(grp));
    maskGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(mask));
    oGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(o));
    (void)v_scale;  // v_scale 改在 GrpAttnAsm 输出侧乘（per-channel 反量化）

    MatmulImpl<PV_A_TYPE, PV_B_TYPE, PV_C_TYPE, PV_BIAS_TYPE, kPvBatchCfg> mm;
    AscendC::tiling::TCubeTiling *pvTiling =
        reinterpret_cast<AscendC::tiling::TCubeTiling *>(taddr + 340);
    if (g_coreType == AIC) {
        if (stage & 4) {
            mm.SetSubBlockIdx(0);
            mm.Init(pvTiling, &pipe);
        }
    }

    // 每次 SoftMax 合并的 head 数（host 侧算好，tiling 与该 M 一致）
    const int32_t smHeads = (tilingData.smHeads == 0) ? 1 : static_cast<int32_t>(tilingData.smHeads);
    // 只对每个 head 的 kRows=8 个有效行做 softmax（kMP=16 的补齐行输出被 Asm 丢弃）
    const int32_t smRows = smHeads * chunkRows;
    // 合并 4 个 head 时 sF/pF 各 57KB（bls=224），gather 分块同时收窄以留在 UB 预算内
    const int32_t chunk = (smHeads >= 4 || gq > 1) ? 8 : kChunkPv;

    TBuf<TPosition::VECCALC> bBuf;
    const int32_t metaRows = groups * kBW * gq;
    const bool useMeta = (groups <= kMaxG) && (metaRows <= kMaxRows) && (metaRows > 0);
    const int32_t plenSlots = (groups + 7) & ~7;
    const int32_t grpSlots = (groups * kBW + 7) & ~7;
    const int32_t lensSlots = (metaRows + 7) & ~7;
    const int32_t metaInts = plenSlots + grpSlots + lensSlots;
    LocalTensor<int32_t> plensL, grpL, lensL;
    LocalTensor<int32_t> bMeta;
    LocalTensor<float> bMask;
    LocalTensor<float> bSF;
    LocalTensor<float> bL;
    LocalTensor<float> bMax;
    LocalTensor<int32_t> bSlot;
    LocalTensor<uint8_t> bTmp;
    LocalTensor<int8_t> bGIn0, bGIn1;
    LocalTensor<half> bGOut0, bGOut1;
    // 手动事件 ID 从 TPipe 事件池分配，避免与 TQue 内部事件冲突
    TEventID evM2S = 0, evVM3 = 0, evVM2 = 0, evM2V = 0, evSV = 0, evM3V = 0;
    TEventID evVM3_b = 0, evVM2_b = 0, evM2V_b = 0, evM3V_b = 0;
    if (g_coreType != AIC) {
        const int32_t gatherElems = chunk * kQkvW;
        const int32_t pElems = smRows * bls;
        // metaBuf 放最前：与 Phase A 同为 UB 偏移 0，内容跨 pipe.Reset() 保留
        // 单一大 TBuf 合并固定缓冲（meta 放偏移 0，跨 pipe.Reset 复用）
        const int32_t bMetaBytes = ((metaInts * 4 + 31) / 32) * 32;
        const int32_t bMaskBytes = (((chunkRows * bls + 64) * 4 + 31) / 32) * 32;
        const int32_t bSFBytes = (pElems * 4 + 31) / 32 * 32;
        const int32_t bRedBytes = (((smRows * 8 + 128) * 4 + 31) / 32) * 32;
        const int32_t bSlotBytes = ((bls * 4 + 31) / 32) * 32;
        const int32_t bTmpBytes = ((static_cast<int32_t>(tilingData.tmpBytes) + 31) / 32) * 32;
        const int32_t offBMask = bMetaBytes;
        const int32_t offBSF = offBMask + bMaskBytes;
        const int32_t offBL = offBSF + bSFBytes;
        const int32_t offBMax = offBL + bRedBytes;
        const int32_t offBSlot = offBMax + bRedBytes;
        const int32_t offBTmp = offBSlot + bSlotBytes;
        // V gather 输入/输出与 P 出口手工双缓冲并入 bBuf（去掉 inQ/outQ 两个 TQue
        // 的 InitBuffer 与逐 chunk Alloc/EnQue/DeQue/Free 开销；V gather 做
        // MTE2 与 Cast/MTE3 双缓冲流水）
        const int32_t gInBytes = ((gatherElems * static_cast<int32_t>(sizeof(int8_t)) + 31) / 32) * 32;
        const int32_t gOutElems = (pElems > gatherElems) ? pElems : gatherElems;
        const int32_t gOutBytes = ((gOutElems * static_cast<int32_t>(sizeof(half)) + 31) / 32) * 32;
        const int32_t offGIn0 = offBTmp + bTmpBytes;
        const int32_t offGIn1 = offGIn0 + gInBytes;
        const int32_t offGOut0 = offGIn1 + gInBytes;
        const int32_t offGOut1 = offGOut0 + gOutBytes;
        pipe.InitBuffer(bBuf, offGOut1 + gOutBytes);
        bMeta = bBuf.Get<int32_t>()[0];
        bMask = bBuf.Get<float>()[offBMask >> 2];
        bSF = bBuf.Get<float>()[offBSF >> 2];
        bL = bBuf.Get<float>()[offBL >> 2];
        bMax = bBuf.Get<float>()[offBMax >> 2];
        bSlot = bBuf.Get<int32_t>()[offBSlot >> 2];
        bTmp = bBuf.Get<uint8_t>()[offBTmp];
        bGIn0 = bBuf.Get<int8_t>()[offGIn0];
        bGIn1 = bBuf.Get<int8_t>()[offGIn1];
        bGOut0 = bBuf.Get<half>()[offGOut0 >> 1];
        bGOut1 = bBuf.Get<half>()[offGOut1 >> 1];
        evM2S = pipe.AllocEventID<HardEvent::MTE2_S>();
        evVM3 = pipe.AllocEventID<HardEvent::V_MTE3>();
        evVM2 = pipe.AllocEventID<HardEvent::V_MTE2>();
        evM2V = pipe.AllocEventID<HardEvent::MTE2_V>();
        evSV = pipe.AllocEventID<HardEvent::S_V>();
        evM3V = pipe.AllocEventID<HardEvent::MTE3_V>();
        evVM3_b = pipe.AllocEventID<HardEvent::V_MTE3>();
        evVM2_b = pipe.AllocEventID<HardEvent::V_MTE2>();
        evM2V_b = pipe.AllocEventID<HardEvent::MTE2_V>();
        evM3V_b = pipe.AllocEventID<HardEvent::MTE3_V>();
        if (useMeta) {
            // Phase A 已把 plens/grp/lens 载入 UB 偏移 0（metaBuf 同尺寸同布局），直接复用
            LocalTensor<int32_t> meta = bMeta;
            plensL = meta[0];
            grpL = meta[plenSlots];
            lensL = meta[plenSlots + grpSlots];
        }
        // mask 在每个 chunk 循环内按 W 重新载入或 Duplicate，无需初始化底值
    }

    const int32_t iters = (groups + blocks - 1) / blocks;
    // 不再需要清零空隙：布局「后缀在前 + 前缀紧随」后有效列连续，
    // cube 侧 SetTail 只读 [0,nEnd)，[nEnd, bls) 既不写也不读。
    for (int32_t it = 0; it < iters; ++it) {
        const int32_t g = blk + it * blocks;
        const bool active = (g < groups);
        // 每组独占一个 workspace 槽（AIV 跑在前面也不会覆盖 cube 还没读的 tile）
        const int32_t slot = it & 3;   // 与 host 的 4 槽布局一致
        __gm__ uint8_t *ws = (reinterpret_cast<__gm__ uint8_t *>(workspace) + tilingData.qkWsBytes) +
                             (static_cast<int64_t>(blk) * tilingData.wsPerBlock +
                              static_cast<int64_t>(slot) * tilingData.wsPerIter);
        GlobalTensor<half> vTileGm;
        GlobalTensor<half> pGm;
        vTileGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(ws + tilingData.wsV));
        pGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(ws + tilingData.wsP));

        // 组内 4 个 beam 位的真实行号（-1 = 该位空缺）。packed 后缀布局（无 padding）：
        // 每行后缀长度 suf_j = lens[row] - plen（夹在 [0,kSM]），按行序紧排在
        // [0, sufTot)，前缀紧随 [sufTot, sufTot+nPre)，nEnd = sufTot + min(plen, bp)。
        // AIC/AIV 各算一遍（MIX 模式下两侧地址空间独立）。
        int32_t rowIn[kBW];
        int32_t suf[kBW];
        int32_t s0[kBW];
        int32_t nEnd = bls;
        int32_t plen = 0;
        int32_t sufTot = 0;
        int32_t nPre = 0;
        const bool useUbMeta = useMeta && (g_coreType != AIC);
        if (active) {
            for (int32_t j = 0; j < kBW; ++j) {
                rowIn[j] = useUbMeta ? grpL.GetValue(g * kBW + j)
                                     : grpGm.GetValue(g * kBW + j);
            }
            plen = useUbMeta ? plensL.GetValue(g) : plenGm.GetValue(g);
            nPre = (plen < bp) ? plen : bp;
            int32_t acc = 0;
            for (int32_t j = 0; j < kBW; ++j) {
                int32_t lv = 0;
                if (rowIn[j] >= 0) {
                    const int32_t li = rowIn[j] * gq + (gq - 1);
                    lv = useUbMeta ? lensL.GetValue(li) : lensGm.GetValue(li);
                }
                int32_t s = (rowIn[j] >= 0) ? (lv - plen) : 0;
                if (s < 0) {
                    s = 0;
                }
                if (s > kSM) {
                    s = kSM;
                }
                suf[j] = s;
                s0[j] = acc;
                acc += s;
            }
            sufTot = acc;
            nEnd = sufTot + nPre;
            if (nEnd < 1) {
                nEnd = 1;   // 图捕获 dummy（suf=0, plen=0）：保留 1 列有效填充槽位
            }
            if (nEnd > bls) {
                nEnd = bls;
            }
        }
        // P 紧凑行宽（cube K 维必须 16 对齐），V tile 尾部 [nEnd, nEndPad) 补零
        const int32_t nEndPad = (nEnd + 15) & ~15;

        if (active && (g_coreType != AIC)) {
            // ---- slots 一次性搬进 UB ----
            LocalTensor<int32_t> slotL = bSlot;
            DataCopy(slotL, slotsGm[static_cast<int64_t>(g) * bls], bls);
            SetFlag<HardEvent::MTE2_S>(evM2S);
            WaitFlag<HardEvent::MTE2_S>(evM2S);
            // ---- V gather（int8，每 token 1KB）+ int8→half cast ----
            // 手工双缓冲流水：下一 chunk 的 MTE2 与当前 chunk 的 Cast/MTE3 重叠。
            constexpr int32_t kTokBlk = kQkvW / 32;  // int8: 每 token 32 个 32B 块
            if (stage & 1) {
                SetFlag<HardEvent::V_MTE2>(evVM2);
                SetFlag<HardEvent::V_MTE2>(evVM2_b);
                SetFlag<HardEvent::MTE3_V>(evM3V);
                SetFlag<HardEvent::MTE3_V>(evM3V_b);
                int32_t vChunkIdx = 0;
                int32_t vMy = 0;
                int32_t vPrevT0 = -1;
                int32_t vPrevN = 0;
                for (int32_t t0 = 0; t0 < nEnd; t0 += chunk, ++vChunkIdx) {
                    if ((vChunkIdx & 1) != sub) {
                        continue;
                    }
                    const int32_t n = (nEnd - t0 < chunk) ? (nEnd - t0) : chunk;
                    const bool s1 = ((vMy & 1) != 0);
                    WaitFlag<HardEvent::V_MTE2>(s1 ? evVM2_b : evVM2);
                    LocalTensor<int8_t> t = s1 ? bGIn1 : bGIn0;
                    int32_t c = 0;
                    while (c < n) {
                        const int32_t slot = slotL.GetValue(t0 + c);
                        int32_t d = 1;
                        if (c + 1 < n) {
                            const int32_t d1 = slotL.GetValue(t0 + c + 1) - slot;
                            // 解码步分配使同一 beam 跨步槽位呈常数步长（= 每步行数，
                            // 如 bs=256 时为 1024）；srcStride 上限 65535 个 32B 块 →
                            // d <= 2048。放宽到 2048 后后缀一次 DataCopy 搬多 token。
                            if (d1 > 0 && d1 <= 2048) {
                                d = d1;
                            }
                        }
                        int32_t runLen = 1;
                        if (d == 1) {
                            while (c + runLen < n && runLen < chunk &&
                                   slotL.GetValue(t0 + c + runLen) == slot + runLen) {
                                ++runLen;
                            }
                            DataCopy(t[c * kQkvW], vGm[static_cast<int64_t>(slot) * kQkvW],
                                     runLen * kQkvW);
                        } else {
                            while (c + runLen < n && runLen < 128 &&
                                   slotL.GetValue(t0 + c + runLen) == slot + runLen * d) {
                                ++runLen;
                            }
                            DataCopyParams p;
                            p.blockCount = static_cast<uint16_t>(runLen);
                            p.blockLen = static_cast<uint16_t>(kTokBlk);
                            p.srcStride = static_cast<uint16_t>((d - 1) * kTokBlk);
                            p.dstStride = 0;
                            DataCopy(t[c * kQkvW], vGm[static_cast<int64_t>(slot) * kQkvW], p);
                        }
                        c += runLen;
                    }
                    SetFlag<HardEvent::MTE2_V>(s1 ? evM2V_b : evM2V);
                    if (vPrevT0 >= 0) {
                        const bool p1 = (((vMy - 1) & 1) != 0);
                        LocalTensor<int8_t> pt = p1 ? bGIn1 : bGIn0;
                        LocalTensor<half> pod = p1 ? bGOut1 : bGOut0;
                        WaitFlag<HardEvent::MTE2_V>(p1 ? evM2V_b : evM2V);
                        WaitFlag<HardEvent::MTE3_V>(p1 ? evM3V_b : evM3V);
                        Cast(pod, pt, RoundMode::CAST_NONE, vPrevN * kQkvW);
                        SetFlag<HardEvent::V_MTE2>(p1 ? evVM2_b : evVM2);
                        SetFlag<HardEvent::V_MTE3>(p1 ? evVM3_b : evVM3);
                        WaitFlag<HardEvent::V_MTE3>(p1 ? evVM3_b : evVM3);
                        DataCopy(vTileGm[static_cast<int64_t>(vPrevT0) * kQkvW], pod,
                                 vPrevN * kQkvW);
                        SetFlag<HardEvent::MTE3_V>(p1 ? evM3V_b : evM3V);
                    }
                    vPrevT0 = t0;
                    vPrevN = n;
                    vMy++;
                }
                if (vPrevT0 >= 0) {
                    const bool p1 = (((vMy - 1) & 1) != 0);
                    LocalTensor<int8_t> pt = p1 ? bGIn1 : bGIn0;
                    LocalTensor<half> pod = p1 ? bGOut1 : bGOut0;
                    WaitFlag<HardEvent::MTE2_V>(p1 ? evM2V_b : evM2V);
                    WaitFlag<HardEvent::MTE3_V>(p1 ? evM3V_b : evM3V);
                    Cast(pod, pt, RoundMode::CAST_NONE, vPrevN * kQkvW);
                    SetFlag<HardEvent::V_MTE2>(p1 ? evVM2_b : evVM2);
                    SetFlag<HardEvent::V_MTE3>(p1 ? evVM3_b : evVM3);
                    WaitFlag<HardEvent::V_MTE3>(p1 ? evVM3_b : evVM3);
                    DataCopy(vTileGm[static_cast<int64_t>(vPrevT0) * kQkvW], pod,
                             vPrevN * kQkvW);
                    SetFlag<HardEvent::MTE3_V>(p1 ? evM3V_b : evM3V);
                }
                // 清空四槽挂起标志，保持事件状态干净（后续 mask/softmax 复用事件）
                WaitFlag<HardEvent::V_MTE2>(evVM2);
                WaitFlag<HardEvent::V_MTE2>(evVM2_b);
                WaitFlag<HardEvent::MTE3_V>(evM3V);
                WaitFlag<HardEvent::MTE3_V>(evM3V_b);
            }
            // ---- V tile 尾部 [nEnd, nEndPad) 补零（避免 cube 读到未初始化的 NaN）----
            if (sub == 0) {
                for (int32_t t0 = nEnd; t0 < nEndPad; t0 += chunk) {
                    const int32_t n = (nEndPad - t0 < chunk) ? (nEndPad - t0) : chunk;
                    Duplicate(bGOut0, static_cast<half>(0.0f), n * kQkvW);
                    SetFlag<HardEvent::V_MTE3>(evVM3);
                    WaitFlag<HardEvent::V_MTE3>(evVM3);
                    DataCopy(vTileGm[static_cast<int64_t>(t0) * kQkvW], bGOut0, n * kQkvW);
                    SetFlag<HardEvent::MTE3_V>(evM3V);
                    WaitFlag<HardEvent::MTE3_V>(evM3V);
                }
            }
            if ((stage & 2) && (tilingData.qkStage & 4)) {
                CrossCoreWaitFlag(static_cast<uint16_t>(2 + it));
            }
            // ---- 逐 chunk：搬 mask → softmax → 写 P_chunk（V tile 组内共享）----
            const int32_t W = nEndPad;
            // 就地构造 SoftMaxTiling（与 host 公式一致；每组一次，避免 1KB tiling 表
            // 被每核每层 GET_TILING_DATA 标量拷贝）
            AscendC::tiling::SoftMaxTiling smT{};
            {
                const uint32_t smM = static_cast<uint32_t>(smRows);
                const uint32_t kk = static_cast<uint32_t>(W);
                const uint32_t elemPerBlk = 8u;
                const uint32_t workElems =
                    tilingData.tmpBytes / static_cast<uint32_t>(sizeof(float));
                uint32_t splitM = workElems / (elemPerBlk + 64u);
                if (splitM > smM) {
                    splitM = smM;
                }
                if (splitM < smM && splitM > 8u) {
                    splitM = splitM / 8u * 8u;
                }
                if (splitM == 0u) {
                    splitM = 1u;
                }
                smT.srcM = smM;
                smT.srcK = kk;
                smT.srcSize = smM * kk;
                smT.outMaxM = smM;
                smT.outMaxK = elemPerBlk;
                smT.outMaxSize = smM * elemPerBlk;
                smT.reduceM = splitM;
                smT.reduceK = elemPerBlk;
                smT.reduceSize = splitM * elemPerBlk;
                smT.splitM = splitM;
                smT.splitK = kk;
                smT.splitSize = splitM * kk;
                smT.rangeM = smM / splitM;
                smT.tailM = smM % splitM;
                smT.tailSplitSize = smT.tailM * kk;
                smT.tailReduceSize = smT.tailM * elemPerBlk;
            }
            LocalTensor<float> mask = bMask;
            LocalTensor<float> sF = bSF;
            DataCopyParams sLoad;
            sLoad.blockCount = static_cast<uint16_t>(chunkRows);
            sLoad.blockLen = static_cast<uint16_t>(W * sizeof(float) / 32);
            sLoad.srcStride = static_cast<uint16_t>((bls - W) * sizeof(float) / 32);
            sLoad.dstStride = 0;
            for (int32_t c = 0; c < chunks; ++c) {
                const int64_t gc = static_cast<int64_t>(g) * chunks + c;
                const int64_t pOff = static_cast<int64_t>(c) * pChunkElems;
                if (stage & 8) {
                    if (tilingData.maskFromGm != 0) {
                        SetFlag<HardEvent::V_MTE2>(evVM2);
                        WaitFlag<HardEvent::V_MTE2>(evVM2);
                        DataCopyParams mLoad;
                        mLoad.blockCount = static_cast<uint16_t>(chunkRows);
                        mLoad.blockLen = static_cast<uint16_t>(W * sizeof(float) / 32);
                        mLoad.srcStride = static_cast<uint16_t>((bls - W) * sizeof(float) / 32);
                        mLoad.dstStride = 0;
                        const int64_t maskOff =
                            (static_cast<int64_t>(g) * maskRowsPerGroup +
                             static_cast<int64_t>(c) * chunkRows) * bls;
                        DataCopy(mask, maskGm[maskOff], mLoad);
                        SetFlag<HardEvent::MTE2_V>(evM2V);
                        WaitFlag<HardEvent::MTE2_V>(evM2V);
                    } else {
                        SetFlag<HardEvent::S_V>(evSV);
                        WaitFlag<HardEvent::S_V>(evSV);
                        Duplicate(mask, kNegInf, chunkRows * W);
                        for (int32_t r = 0; r < chunkRows; ++r) {
                            const int32_t jql = r / kRows;
                            const int32_t b = (r % kRows) / kHeads;
                            const int32_t jq = c * chunkQ + jql;
                            if (rowIn[b] < 0) {
                                continue;
                            }
                            int32_t lv = 0;
                            if (useMeta) {
                                lv = lensL.GetValue(rowIn[b] * gq + jq);
                            } else {
                                lv = lensGm.GetValue(rowIn[b] * gq + jq);
                            }
                            int32_t sj = lv - plen;
                            if (sj < 0) {
                                sj = 0;
                            }
                            if (sj > kSM) {
                                sj = kSM;
                            }
                            FillWindow(mask[r * W], sufTot, sufTot + nPre, 0.0f);
                            FillWindow(mask[r * W], s0[b], s0[b] + sj, 0.0f);
                        }
                        SetFlag<HardEvent::V_MTE3>(evVM3);
                        WaitFlag<HardEvent::V_MTE3>(evVM3);
                    }
                }
                SetFlag<HardEvent::MTE3_V>(evM3V);
                int32_t hIter = 0;
                for (int32_t h0 = 0; h0 < kKVH && (stage & 2); h0 += smHeads, ++hIter) {
                    if ((hIter & 1) != sub) {
                        continue;
                    }
                    const int32_t n = (kKVH - h0 < smHeads) ? (kKVH - h0) : smHeads;
                    const int32_t rows = n * chunkRows;
                    const int32_t elems = rows * W;
                    for (int32_t hh = 0; hh < n; ++hh) {
                        DataCopy(sF[hh * chunkRows * W],
                                 sGm[(gc * kKVH + h0 + hh) * mChunk * bls], sLoad);
                    }
                    SetFlag<HardEvent::MTE2_V>(evM2V);
                    WaitFlag<HardEvent::MTE2_V>(evM2V);
                    for (int32_t hh = 0; hh < n; ++hh) {
                        Muls(sF[hh * chunkRows * W], sF[hh * chunkRows * W], scale,
                             chunkRows * W);
                        Add(sF[hh * chunkRows * W], sF[hh * chunkRows * W], mask,
                            chunkRows * W);
                    }
                    const SoftMaxShapeInfo shapeN{
                        static_cast<uint32_t>(rows), static_cast<uint32_t>(W),
                        static_cast<uint32_t>(rows), static_cast<uint32_t>(W)};
                    SoftMax<float, false, false>(sF, bL, bMax,
                                                 sF, bTmp, smT, shapeN);
                    WaitFlag<HardEvent::MTE3_V>(evM3V);
                    Cast(bGOut0, sF, RoundMode::CAST_RINT, elems);
                    // 就地 softmax 后 Cast 读 sF；必须等 Cast 完成才允许下一 head 的 S 载入覆盖 sF
                    SetFlag<HardEvent::V_MTE2>(evVM2);
                    WaitFlag<HardEvent::V_MTE2>(evVM2);
                    SetFlag<HardEvent::V_MTE3>(evVM3);
                    WaitFlag<HardEvent::V_MTE3>(evVM3);
                    for (int32_t hh = 0; hh < n; ++hh) {
                        DataCopy(pGm[pOff + static_cast<int64_t>(h0 + hh) * mChunk * W],
                                 bGOut0[hh * chunkRows * W], chunkRows * W);
                    }
                    SetFlag<HardEvent::MTE3_V>(evM3V);
                }
                WaitFlag<HardEvent::MTE3_V>(evM3V);
                SetFlag<HardEvent::V_MTE3>(evVM3);
                WaitFlag<HardEvent::V_MTE3>(evVM3);
            }
        }

        if (active && (g_coreType != AIC) && (stage & 2)) {
            // P 写回 MTE3 完成后通知同 block 的 AIC 做 P·V（flag id = 4 + it）
            CrossCoreSetFlag<0x2, PIPE_MTE3>(static_cast<uint16_t>(4 + it));
        }
        if (active && (g_coreType == AIC) && (stage & 4)) {
            if (stage & 2) {
                CrossCoreWaitFlag(static_cast<uint16_t>(4 + it));
            }
            // ---- 每 chunk 每 mmBatch 个 head 一次 IterateBatch（M=mChunk） ----
            const int32_t mmBatch =
                (tilingData.mmBatch == 0) ? 4 : static_cast<int32_t>(tilingData.mmBatch);
            for (int32_t c = 0; c < chunks; ++c) {
                const int64_t gc = static_cast<int64_t>(g) * chunks + c;
                const int64_t pOff = static_cast<int64_t>(c) * pChunkElems;
                for (int32_t h0 = 0; h0 < kKVH; h0 += mmBatch) {
                    mm.SetTail(mChunk, kD, nEndPad);
                    mm.SetTensorA(
                        pGm[pOff + static_cast<int64_t>(h0) * mChunk * nEndPad], false);
                    mm.SetTensorB(vTileGm[h0 * kD], false);
                    mm.SetBatchNum(mmBatch, mmBatch);
                    mm.IterateBatch(
                        oGm[(gc * kKVH + h0) * mChunk * kD], false, 0, false, 0, 0, 0);
                }
            }
            // O 写回完成后通知同 block 的 AIV 做 Phase C Asm（flag id = 6 + it）
            CrossCoreSetFlag<0x2, PIPE_FIX>(static_cast<uint16_t>(6 + it));
        }
    }
    if (g_coreType == AIC) {
        if (stage & 4) {
            mm.End();
        }
    }

    }
    // ===================== Phase C: Asm（O half → *v_scale → bf16 拼行写 out） =====================
    // 融合原 GrpAttnAsm 独立 kernel：省一次 kernel 启动/调度地板；AIV 在 Phase B
    // 末尾等待 AIC 的 PV matmul 完成旗标（6+it）后直接消费 O。
    if (g_coreType != AIC) {
        PipeBarrier<PIPE_ALL>();
    }
    pipe.Reset();
    if (g_coreType != AIC) {
        const int32_t groups = static_cast<int32_t>(tilingData.groups);
        const int32_t gq = (tilingData.gq == 0) ? 1 : static_cast<int32_t>(tilingData.gq);
        const int32_t chunkQ = (tilingData.chunkQ == 0)
                                   ? ((gq == 1) ? 1 : ((gq > 4) ? 4 : gq))
                                   : static_cast<int32_t>(tilingData.chunkQ);
        const int32_t chunks = (tilingData.chunks == 0)
                                   ? ((gq == 1) ? 1 : ((gq + chunkQ - 1) / chunkQ))
                                   : static_cast<int32_t>(tilingData.chunks);
        const int32_t mChunk = (tilingData.mChunk == 0)
                                   ? ((gq == 1) ? kMP : (chunkQ * kRows))
                                   : static_cast<int32_t>(tilingData.mChunk);
        const int32_t blocks = static_cast<int32_t>(GetBlockNum());
        const int32_t sub = static_cast<int32_t>(GetSubBlockIdx());
        const int32_t blk = static_cast<int32_t>(GetBlockIdx()) >> 1;
        if (blk >= groups) {
            return;  // 无任务 block 跳过 Phase C prologue（vScale 32KB 加载等）
        }
        const int32_t bs = static_cast<int32_t>(tilingData.outBs);
        const uint32_t pvStage = tilingData.pvStage;

        GlobalTensor<half> oGm;
        GlobalTensor<int32_t> grpGm;
        GlobalTensor<float> vScaleGm;
        GlobalTensor<bfloat16_t> outGm;
        oGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(o));
        grpGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(grp));
        vScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(v_scale_rep));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out));

        TQue<QuePosition::VECOUT, 1> tileQ;
        TBuf<TPosition::VECCALC> cBuf;
        pipe.InitBuffer(tileQ, 1, kBW * kOutRow * sizeof(bfloat16_t));
        const int32_t cOAllBytes = kAllElems * 2;
        const int32_t cFBytes = kAllElems * 4;
        const int32_t cBfBytes = kAllElems * 2;
        const int32_t offCOAll = 0;
        const int32_t offCF = cOAllBytes;
        const int32_t offCBfA = offCF + cFBytes;
        const int32_t offCBfB = offCBfA + cBfBytes;
        const int32_t offCVS = offCBfB + cBfBytes;
        pipe.InitBuffer(cBuf, offCVS + cFBytes);
        LocalTensor<half> oAll = cBuf.Get<half>()[offCOAll >> 1];
        LocalTensor<float> of = cBuf.Get<float>()[offCF >> 2];
        LocalTensor<bfloat16_t> obA = cBuf.Get<bfloat16_t>()[offCBfA >> 1];
        LocalTensor<bfloat16_t> obB = cBuf.Get<bfloat16_t>()[offCBfB >> 1];
        LocalTensor<float> vScaleL = cBuf.Get<float>()[offCVS >> 2];
        DataCopy(vScaleL, vScaleGm[0], kAllElems);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

        const int32_t iters = (groups + blocks - 1) / blocks;
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        int32_t bufIdx = 0;
        for (int32_t it = 0; it < iters; ++it) {
            const int32_t g = blk + it * blocks;
            if (g >= groups) {
                break;
            }
            if ((pvStage & 4) == 0) {
                continue;
            }
            CrossCoreWaitFlag(static_cast<uint16_t>(6 + it));
            int32_t rowIn[kBW];
            for (int32_t j = 0; j < kBW; ++j) {
                rowIn[j] = grpGm.GetValue(g * kBW + j);
            }
            const bool contig = (rowIn[0] >= 0) && (rowIn[1] == rowIn[0] + 1) &&
                                (rowIn[2] == rowIn[0] + 2) &&
                                (rowIn[3] == rowIn[0] + 3);
            const bool allPad = (rowIn[0] < 0) && (rowIn[1] < 0) &&
                                (rowIn[2] < 0) && (rowIn[3] < 0);
            if (allPad) {
                continue;
            }
            constexpr uint16_t kCopyBlkLen =
                static_cast<uint16_t>((kHeads * kD * sizeof(bfloat16_t)) / 32);
            constexpr uint16_t kCopyDstStride = static_cast<uint16_t>(
                ((kOutRow - kHeads * kD) * sizeof(bfloat16_t)) / 32);
            DataCopyParams cp;
            cp.blockCount = static_cast<uint16_t>(kBW);
            cp.blockLen = kCopyBlkLen;
            cp.srcStride = 0;
            cp.dstStride = kCopyDstStride;
            const uint16_t directDstStride = static_cast<uint16_t>(
                (gq * kOutRow - kHeads * kD) * sizeof(bfloat16_t) / 32);
            for (int32_t c = 0; c < chunks; ++c) {
                const int64_t gc = static_cast<int64_t>(g) * chunks + c;
                for (int32_t jql = sub; jql < chunkQ; jql += 2) {
                    const int32_t jq = c * chunkQ + jql;
                    if (contig) {
                        const bool curA = ((bufIdx & 1) == 0);
                        const event_t evB = curA ? EVENT_ID0 : EVENT_ID1;
                        LocalTensor<bfloat16_t> ob = curA ? obA : obB;
                        bufIdx += 1;
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                        DataCopy(oAll[0],
                                 oGm[gc * kKVH * mChunk * kD + jql * kRows * kD],
                                 DataCopyParams{
                                     static_cast<uint16_t>(kKVH),
                                     static_cast<uint16_t>(kHeadElems * sizeof(half) / 32),
                                     static_cast<uint16_t>((mChunk * kD - kHeadElems) * sizeof(half) / 32),
                                     0});
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        Cast(of, oAll, RoundMode::CAST_NONE, kAllElems);
                        Mul(of, of, vScaleL, kAllElems);
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE3_V>(evB);
                        Cast(ob, of, RoundMode::CAST_RINT, kAllElems);
                        SetFlag<HardEvent::V_MTE3>(evB);
                        WaitFlag<HardEvent::V_MTE3>(evB);
                        const int64_t baseRow = static_cast<int64_t>(rowIn[0]) * gq + jq;
                        for (int32_t h = 0; h < kKVH; ++h) {
                            DataCopyParams dp;
                            dp.blockCount = static_cast<uint16_t>(kBW);
                            dp.blockLen = kCopyBlkLen;
                            dp.srcStride = 0;
                            dp.dstStride = directDstStride;
                            DataCopy(outGm[baseRow * kOutRow + h * kHeads * kD],
                                     ob[h * kHeadElems], dp);
                        }
                        SetFlag<HardEvent::MTE3_V>(evB);
                        continue;
                    }
                    LocalTensor<bfloat16_t> outTile = tileQ.AllocTensor<bfloat16_t>();
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    DataCopy(oAll[0],
                             oGm[gc * kKVH * mChunk * kD + jql * kRows * kD],
                             DataCopyParams{static_cast<uint16_t>(kKVH),
                                            static_cast<uint16_t>(kHeadElems * sizeof(half) / 32),
                                            static_cast<uint16_t>((mChunk * kD - kHeadElems) * sizeof(half) / 32),
                                            0});
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    Cast(of, oAll, RoundMode::CAST_NONE, kAllElems);
                    Mul(of, of, vScaleL, kAllElems);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                    Cast(obA, of, RoundMode::CAST_RINT, kAllElems);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    for (int32_t h = 0; h < kKVH; ++h) {
                        DataCopy(outTile[h * kHeads * kD], obA[h * kHeadElems], cp);
                    }
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    tileQ.EnQue(outTile);
                    outTile = tileQ.DeQue<bfloat16_t>();
                    for (int32_t j = 0; j < kBW; ++j) {
                        const int32_t dst =
                            (rowIn[j] >= 0) ? (rowIn[j] * gq + jq) : bs;
                        DataCopy(outGm[static_cast<int64_t>(dst) * kOutRow],
                                 outTile[j * kOutRow], kOutRow);
                    }
                    tileQ.FreeTensor(outTile);
                }
            }
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    }
}
