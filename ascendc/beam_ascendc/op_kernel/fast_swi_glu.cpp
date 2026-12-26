// FastSwiGlu：npu_swiglu 的 AIV 专用实现（[rows, 6144] bf16 -> [rows, 3072] bf16）。
// 数值语义与 torch_npu.npu_swiglu 对齐：out = bf16(silu(gate_fp32) * up_fp32)，
// gate/up 各占输入最后一维的前/后 3072。
// 多行 tile 双缓冲 + 两行交错执行（隐藏单行向量依赖链延迟）。
#include "kernel_operator.h"
#include "fast_swi_glu_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t kIn = 6144;
constexpr int32_t kOut = 3072;
constexpr int32_t kR = 2;
constexpr int32_t kTileIn = kR * kIn;
constexpr int32_t kTileOut = kR * kOut;
}  // namespace

__aicore__ inline void swiglu_one_row(
    const LocalTensor<bfloat16_t> &in, const LocalTensor<bfloat16_t> &out,
    const LocalTensor<float> &gf, const LocalTensor<float> &uf,
    const LocalTensor<float> &tf)
{
    Cast(gf, in[0], RoundMode::CAST_NONE, kOut);
    Cast(uf, in[kOut], RoundMode::CAST_NONE, kOut);
    Muls(tf, gf, -1.0f, kOut);
    Exp(tf, tf, kOut);
    Adds(tf, tf, 1.0f, kOut);
    Reciprocal(tf, tf, kOut);
    Mul(gf, gf, tf, kOut);
    Mul(gf, gf, uf, kOut);
    Cast(out, gf, RoundMode::CAST_RINT, kOut);
}

__aicore__ inline void swiglu_two_rows(
    const LocalTensor<bfloat16_t> &ina, const LocalTensor<bfloat16_t> &outa,
    const LocalTensor<float> &gfa, const LocalTensor<float> &ufa,
    const LocalTensor<float> &tfa,
    const LocalTensor<bfloat16_t> &inb, const LocalTensor<bfloat16_t> &outb,
    const LocalTensor<float> &gfb, const LocalTensor<float> &ufb,
    const LocalTensor<float> &tfb)
{
    Cast(gfa, ina[0], RoundMode::CAST_NONE, kOut);
    Cast(gfb, inb[0], RoundMode::CAST_NONE, kOut);
    Cast(ufa, ina[kOut], RoundMode::CAST_NONE, kOut);
    Cast(ufb, inb[kOut], RoundMode::CAST_NONE, kOut);
    Muls(tfa, gfa, -1.0f, kOut);
    Muls(tfb, gfb, -1.0f, kOut);
    Exp(tfa, tfa, kOut);
    Exp(tfb, tfb, kOut);
    Adds(tfa, tfa, 1.0f, kOut);
    Adds(tfb, tfb, 1.0f, kOut);
    Reciprocal(tfa, tfa, kOut);
    Reciprocal(tfb, tfb, kOut);
    Mul(gfa, gfa, tfa, kOut);
    Mul(gfb, gfb, tfb, kOut);
    Mul(gfa, gfa, ufa, kOut);
    Mul(gfb, gfb, ufb, kOut);
    Cast(outa, gfa, RoundMode::CAST_RINT, kOut);
    Cast(outb, gfb, RoundMode::CAST_RINT, kOut);
}

extern "C" __global__ __aicore__ void fast_swi_glu(
    GM_ADDR gu, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(FastSwiGluTilingData);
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

    GlobalTensor<bfloat16_t> inGm, outGm;
    inGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gu));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out));

    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf0, inBuf1, outBuf0, outBuf1;
    TBuf<TPosition::VECCALC> gFBufA, gFBufB, uFBufA, uFBufB, tFBufA, tFBufB;
    pipe.InitBuffer(inBuf0, kTileIn * sizeof(bfloat16_t));
    pipe.InitBuffer(inBuf1, kTileIn * sizeof(bfloat16_t));
    pipe.InitBuffer(outBuf0, kTileOut * sizeof(bfloat16_t));
    pipe.InitBuffer(outBuf1, kTileOut * sizeof(bfloat16_t));
    pipe.InitBuffer(gFBufA, kOut * sizeof(float));
    pipe.InitBuffer(gFBufB, kOut * sizeof(float));
    pipe.InitBuffer(uFBufA, kOut * sizeof(float));
    pipe.InitBuffer(uFBufB, kOut * sizeof(float));
    pipe.InitBuffer(tFBufA, kOut * sizeof(float));
    pipe.InitBuffer(tFBufB, kOut * sizeof(float));

    LocalTensor<bfloat16_t> inA = inBuf0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> inB = inBuf1.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> outA = outBuf0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> outB = outBuf1.Get<bfloat16_t>();
    LocalTensor<float> gfa = gFBufA.Get<float>();
    LocalTensor<float> gfb = gFBufB.Get<float>();
    LocalTensor<float> ufa = uFBufA.Get<float>();
    LocalTensor<float> ufb = uFBufB.Get<float>();
    LocalTensor<float> tfa = tFBufA.Get<float>();
    LocalTensor<float> tfb = tFBufB.Get<float>();

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    const int32_t n = end - start;
    const int32_t ntiles = (n + kR - 1) / kR;

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    {
        const int32_t rt = (n < kR) ? n : kR;
        DataCopy(inA, inGm[static_cast<int64_t>(start) * kIn], rt * kIn);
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
                DataCopy(inB, inGm[static_cast<int64_t>(rowN) * kIn], rtN * kIn);
            } else {
                DataCopy(inA, inGm[static_cast<int64_t>(rowN) * kIn], rtN * kIn);
            }
            SetFlag<HardEvent::MTE2_V>(evQ);
        }

        LocalTensor<bfloat16_t> int_ = curA ? inA : inB;
        LocalTensor<bfloat16_t> outt = curA ? outA : outB;

        WaitFlag<HardEvent::MTE2_V>(evP);
        WaitFlag<HardEvent::MTE3_V>(evP);
        if (rt == 2) {
            swiglu_two_rows(
                int_[0], outt[0], gfa, ufa, tfa,
                int_[kIn], outt[kOut], gfb, ufb, tfb);
        } else {
            swiglu_one_row(int_[0], outt[0], gfa, ufa, tfa);
        }
        SetFlag<HardEvent::V_MTE2>(evP);
        SetFlag<HardEvent::V_MTE3>(evP);
        WaitFlag<HardEvent::V_MTE3>(evP);
        DataCopy(outGm[static_cast<int64_t>(base) * kOut], outt, rt * kOut);
        SetFlag<HardEvent::MTE3_V>(evP);
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}
