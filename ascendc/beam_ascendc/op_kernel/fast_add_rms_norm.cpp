// FastAddRmsNorm：npu_add_rms_norm 的 AIV 专用实现（hidden=1024、bf16、eps=1e-6）。
//
// 数值语义与 torch_npu.npu_add_rms_norm 逐位对齐（已用 torch 公式验证）：
//   xout = bf16(fp32(x1) + fp32(x2))
//   rstd = rsqrt(mean(float(xout)^2) + eps)
//   y    = bf16( float(bf16(float(xout) * rstd)) * float(gamma) )
// 多行 tile（kR=8 行）双缓冲 + 两行交错执行：单行向量链 ~16 个依赖算子受流水延迟限制，
// 两行交错可隐藏延迟；归约用显式 BlockReduceSum 树（Add 折半 + 3 级 vcgadd），
// 替代通用 ReduceSum；DMA 每次搬 kR 行摊薄同步开销。
#include "kernel_operator.h"
#include "fast_add_rms_norm_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t kHidden = 1024;
constexpr int32_t kHalf = 512;
constexpr float kInvD = 1.0f / 1024.0f;
constexpr float kEps = 1e-6f;
constexpr float kEpsScaled = kEps * 1024.0f;
constexpr int32_t kR = 8;  // 每 tile 行数（4 对交错）
constexpr int32_t kTile = kR * kHidden;
}  // namespace

__aicore__ inline void rms_reduce_row(
    const LocalTensor<float> &sq, const LocalTensor<float> &halfL,
    const LocalTensor<float> &part, const LocalTensor<float> &part2,
    const LocalTensor<float> &red)
{
    Add(halfL, sq[0], sq[kHalf], kHalf);
    BlockReduceSum<float, true>(part, halfL, 8, 64, 1, 1, 8);
    BlockReduceSum<float, true>(part2, part, 1, 64, 1, 1, 8);
    BlockReduceSum<float, true>(red, part2, 1, 8, 1, 1, 8);
}

__aicore__ inline void rms_one_row(
    const LocalTensor<bfloat16_t> &in1, const LocalTensor<bfloat16_t> &in2,
    const LocalTensor<bfloat16_t> &outY, const LocalTensor<bfloat16_t> &outX,
    const LocalTensor<float> &f1, const LocalTensor<float> &f2,
    const LocalTensor<float> &fs, const LocalTensor<float> &sq,
    const LocalTensor<float> &halfL, const LocalTensor<float> &part,
    const LocalTensor<float> &part2, const LocalTensor<float> &red,
    const LocalTensor<float> &brcb, const LocalTensor<float> &gF)
{
    const BrcbRepeatParams brcbP(1, 8);
    const BinaryRepeatParams bpAll(1, 1, 0, 8, 8, 0);
    Cast(f1, in1, RoundMode::CAST_NONE, kHidden);
    Cast(f2, in2, RoundMode::CAST_NONE, kHidden);
    Add(fs, f1, f2, kHidden);
    Cast(outX, fs, RoundMode::CAST_RINT, kHidden);
    Mul(sq, fs, fs, kHidden);
    rms_reduce_row(sq, halfL, part, part2, red);
    Adds(red, red, kEpsScaled, 8);
    Rsqrt(red, red, 8);
    Brcb(brcb, red, 1, brcbP);
    Mul(fs, fs, brcb, 64, 16, bpAll);
    Mul(fs, fs, gF, kHidden);
    Cast(outY, fs, RoundMode::CAST_RINT, kHidden);
}

__aicore__ inline void rms_two_rows(
    const LocalTensor<bfloat16_t> &in1a, const LocalTensor<bfloat16_t> &in2a,
    const LocalTensor<bfloat16_t> &outYa, const LocalTensor<bfloat16_t> &outXa,
    const LocalTensor<float> &f1a, const LocalTensor<float> &f2a,
    const LocalTensor<float> &fsa, const LocalTensor<float> &sqa,
    const LocalTensor<float> &halfa, const LocalTensor<float> &parta,
    const LocalTensor<float> &part2a, const LocalTensor<float> &reda,
    const LocalTensor<float> &brcba,
    const LocalTensor<bfloat16_t> &in1b, const LocalTensor<bfloat16_t> &in2b,
    const LocalTensor<bfloat16_t> &outYb, const LocalTensor<bfloat16_t> &outXb,
    const LocalTensor<float> &f1b, const LocalTensor<float> &f2b,
    const LocalTensor<float> &fsb, const LocalTensor<float> &sqb,
    const LocalTensor<float> &halfb, const LocalTensor<float> &partb,
    const LocalTensor<float> &part2b, const LocalTensor<float> &redb,
    const LocalTensor<float> &brcbb, const LocalTensor<float> &gF)
{
    const BrcbRepeatParams brcbP(1, 8);
    const BinaryRepeatParams bpAll(1, 1, 0, 8, 8, 0);
    Cast(f1a, in1a, RoundMode::CAST_NONE, kHidden);
    Cast(f1b, in1b, RoundMode::CAST_NONE, kHidden);
    Cast(f2a, in2a, RoundMode::CAST_NONE, kHidden);
    Cast(f2b, in2b, RoundMode::CAST_NONE, kHidden);
    Add(fsa, f1a, f2a, kHidden);
    Add(fsb, f1b, f2b, kHidden);
    Cast(outXa, fsa, RoundMode::CAST_RINT, kHidden);
    Cast(outXb, fsb, RoundMode::CAST_RINT, kHidden);
    Mul(sqa, fsa, fsa, kHidden);
    Mul(sqb, fsb, fsb, kHidden);
    rms_reduce_row(sqa, halfa, parta, part2a, reda);
    rms_reduce_row(sqb, halfb, partb, part2b, redb);
    Adds(reda, reda, kEpsScaled, 8);
    Adds(redb, redb, kEpsScaled, 8);
    Rsqrt(reda, reda, 8);
    Rsqrt(redb, redb, 8);
    Brcb(brcba, reda, 1, brcbP);
    Brcb(brcbb, redb, 1, brcbP);
    Mul(fsa, fsa, brcba, 64, 16, bpAll);
    Mul(fsb, fsb, brcbb, 64, 16, bpAll);
    Mul(fsa, fsa, gF, kHidden);
    Mul(fsb, fsb, gF, kHidden);
    Cast(outYa, fsa, RoundMode::CAST_RINT, kHidden);
    Cast(outYb, fsb, RoundMode::CAST_RINT, kHidden);
}

extern "C" __global__ __aicore__ void fast_add_rms_norm(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR y, GM_ADDR xout,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(FastAddRmsNormTilingData);
    GET_TILING_DATA(tilingData, tiling);

    const int32_t rows = static_cast<int32_t>(tilingData.rows);
    const int32_t blocks = static_cast<int32_t>(tilingData.blocks);
    const int32_t blk = static_cast<int32_t>(GetBlockIdx());
    if (rows <= 0 || blk >= blocks) {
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

    GlobalTensor<bfloat16_t> x1Gm, x2Gm, gGm, yGm, xoGm;
    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x1));
    x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x2));
    gGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gamma));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y));
    xoGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(xout));

    TPipe pipe;
    TBuf<TPosition::VECCALC> gBfBuf, gFBuf;
    TBuf<TPosition::VECCALC> in1Buf0, in1Buf1, in2Buf0, in2Buf1;
    TBuf<TPosition::VECCALC> outYBuf0, outYBuf1, outXBuf0, outXBuf1;
    TBuf<TPosition::VECCALC> f1BufA, f1BufB, f2BufA, f2BufB;
    TBuf<TPosition::VECCALC> fsBufA, fsBufB, sqBufA, sqBufB;
    TBuf<TPosition::VECCALC> halfBufA, halfBufB, partBufA, partBufB, part2BufA, part2BufB;
    TBuf<TPosition::VECCALC> redBufA, redBufB, brcbBufA, brcbBufB;
    pipe.InitBuffer(gBfBuf, kHidden * sizeof(bfloat16_t));
    pipe.InitBuffer(gFBuf, kHidden * sizeof(float));
    pipe.InitBuffer(in1Buf0, kTile * sizeof(bfloat16_t));
    pipe.InitBuffer(in1Buf1, kTile * sizeof(bfloat16_t));
    pipe.InitBuffer(in2Buf0, kTile * sizeof(bfloat16_t));
    pipe.InitBuffer(in2Buf1, kTile * sizeof(bfloat16_t));
    pipe.InitBuffer(outYBuf0, kTile * sizeof(bfloat16_t));
    pipe.InitBuffer(outYBuf1, kTile * sizeof(bfloat16_t));
    pipe.InitBuffer(outXBuf0, kTile * sizeof(bfloat16_t));
    pipe.InitBuffer(outXBuf1, kTile * sizeof(bfloat16_t));
    pipe.InitBuffer(f1BufA, kHidden * sizeof(float));
    pipe.InitBuffer(f1BufB, kHidden * sizeof(float));
    pipe.InitBuffer(f2BufA, kHidden * sizeof(float));
    pipe.InitBuffer(f2BufB, kHidden * sizeof(float));
    pipe.InitBuffer(fsBufA, kHidden * sizeof(float));
    pipe.InitBuffer(fsBufB, kHidden * sizeof(float));
    pipe.InitBuffer(sqBufA, kHidden * sizeof(float));
    pipe.InitBuffer(sqBufB, kHidden * sizeof(float));
    pipe.InitBuffer(halfBufA, kHalf * sizeof(float));
    pipe.InitBuffer(halfBufB, kHalf * sizeof(float));
    pipe.InitBuffer(partBufA, 64 * sizeof(float));
    pipe.InitBuffer(partBufB, 64 * sizeof(float));
    pipe.InitBuffer(part2BufA, 8 * sizeof(float));
    pipe.InitBuffer(part2BufB, 8 * sizeof(float));
    pipe.InitBuffer(redBufA, 64 * sizeof(float));
    pipe.InitBuffer(redBufB, 64 * sizeof(float));
    pipe.InitBuffer(brcbBufA, 64 * sizeof(float));
    pipe.InitBuffer(brcbBufB, 64 * sizeof(float));

    LocalTensor<bfloat16_t> gBf = gBfBuf.Get<bfloat16_t>();
    LocalTensor<float> gF = gFBuf.Get<float>();
    LocalTensor<bfloat16_t> in1A = in1Buf0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> in1B = in1Buf1.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> in2A = in2Buf0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> in2B = in2Buf1.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> outYA = outYBuf0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> outYB = outYBuf1.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> outXA = outXBuf0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> outXB = outXBuf1.Get<bfloat16_t>();
    LocalTensor<float> f1a = f1BufA.Get<float>();
    LocalTensor<float> f1b = f1BufB.Get<float>();
    LocalTensor<float> f2a = f2BufA.Get<float>();
    LocalTensor<float> f2b = f2BufB.Get<float>();
    LocalTensor<float> fsa = fsBufA.Get<float>();
    LocalTensor<float> fsb = fsBufB.Get<float>();
    LocalTensor<float> sqa = sqBufA.Get<float>();
    LocalTensor<float> sqb = sqBufB.Get<float>();
    LocalTensor<float> halfa = halfBufA.Get<float>();
    LocalTensor<float> halfb = halfBufB.Get<float>();
    LocalTensor<float> parta = partBufA.Get<float>();
    LocalTensor<float> partb = partBufB.Get<float>();
    LocalTensor<float> part2a = part2BufA.Get<float>();
    LocalTensor<float> part2b = part2BufB.Get<float>();
    LocalTensor<float> reda = redBufA.Get<float>();
    LocalTensor<float> redb = redBufB.Get<float>();
    LocalTensor<float> brcba = brcbBufA.Get<float>();
    LocalTensor<float> brcbb = brcbBufB.Get<float>();

    DataCopy(gBf, gGm[0], kHidden);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    Cast(gF, gBf, RoundMode::CAST_NONE, kHidden);
    Muls(gF, gF, 32.0f, kHidden);  // 折叠 sqrt(1024)：rstd = 32 * rsqrt(sum + 1024*eps)

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    const int32_t n = end - start;
    const int32_t ntiles = (n + kR - 1) / kR;

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    {
        const int32_t rt = (n < kR) ? n : kR;
        DataCopy(in1A, x1Gm[static_cast<int64_t>(start) * kHidden], rt * kHidden);
        DataCopy(in2A, x2Gm[static_cast<int64_t>(start) * kHidden], rt * kHidden);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    for (int32_t t = 0; t < ntiles; ++t) {
        const bool curA = ((t & 1) == 0);
        const event_t evP = curA ? EVENT_ID0 : EVENT_ID1;
        const event_t evQ = curA ? EVENT_ID1 : EVENT_ID0;
        const int32_t base = start + t * kR;
        const int32_t rt = (n - t * kR < kR) ? (n - t * kR) : kR;

        if (t + 1 < ntiles) {
            const int32_t rowN = start + (t + 1) * kR;
            const int32_t rtN =
                (n - (t + 1) * kR < kR) ? (n - (t + 1) * kR) : kR;
            WaitFlag<HardEvent::V_MTE2>(evQ);
            if (curA) {
                DataCopy(in1B, x1Gm[static_cast<int64_t>(rowN) * kHidden],
                         rtN * kHidden);
                DataCopy(in2B, x2Gm[static_cast<int64_t>(rowN) * kHidden],
                         rtN * kHidden);
            } else {
                DataCopy(in1A, x1Gm[static_cast<int64_t>(rowN) * kHidden],
                         rtN * kHidden);
                DataCopy(in2A, x2Gm[static_cast<int64_t>(rowN) * kHidden],
                         rtN * kHidden);
            }
            SetFlag<HardEvent::MTE2_V>(evQ);
        }

        LocalTensor<bfloat16_t> in1t = curA ? in1A : in1B;
        LocalTensor<bfloat16_t> in2t = curA ? in2A : in2B;
        LocalTensor<bfloat16_t> outYt = curA ? outYA : outYB;
        LocalTensor<bfloat16_t> outXt = curA ? outXA : outXB;

        WaitFlag<HardEvent::MTE2_V>(evP);
        WaitFlag<HardEvent::MTE3_V>(evP);

        int32_t r = 0;
        for (; r + 1 < rt; r += 2) {
            rms_two_rows(
                in1t[r * kHidden], in2t[r * kHidden],
                outYt[r * kHidden], outXt[r * kHidden],
                f1a, f2a, fsa, sqa, halfa, parta, part2a, reda, brcba,
                in1t[(r + 1) * kHidden], in2t[(r + 1) * kHidden],
                outYt[(r + 1) * kHidden], outXt[(r + 1) * kHidden],
                f1b, f2b, fsb, sqb, halfb, partb, part2b, redb, brcbb, gF);
        }
        if (r < rt) {
            rms_one_row(
                in1t[r * kHidden], in2t[r * kHidden],
                outYt[r * kHidden], outXt[r * kHidden],
                f1a, f2a, fsa, sqa, halfa, parta, part2a, reda, brcba, gF);
        }

        SetFlag<HardEvent::V_MTE2>(evP);
        SetFlag<HardEvent::V_MTE3>(evP);
        WaitFlag<HardEvent::V_MTE3>(evP);
        DataCopy(yGm[static_cast<int64_t>(base) * kHidden], outYt, rt * kHidden);
        DataCopy(xoGm[static_cast<int64_t>(base) * kHidden], outXt, rt * kHidden);
        SetFlag<HardEvent::MTE3_V>(evP);
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}
