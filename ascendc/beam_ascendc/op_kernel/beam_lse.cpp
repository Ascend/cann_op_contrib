// BeamLse：逐行完整词表 LSE（替换 torch.logsumexp，后者在 NPU 上只有
// ~640GB/s，而纯 amax/sum 原语可达 1.45TB/s）。
//
// 与 BeamLseTopk 的区别：不带 top-k 候选逻辑（块门控 argmax + 逐块标量
// 回读是那条链的主开销），纯两趟规约：
//   pass1 每块 Max 累加进 UB 向量，整行只做一次 ReduceMax；
//   pass2 每块 Adds(-m) + Exp + Add 累加，整行只做一次 ReduceSum；
// VECIN 用 2 级队列，让 DataCopy 与向量计算重叠。
// 全 -inf / 非有限行输出 -inf，与生产 where(isfinite) 语义一致。
//
// 支持 bf16 输入（tiling.isBf16）：调用方不必再整表 logits.float()（1024×151936
// 约 0.73ms/步），kernel 内按块 Cast 到 fp32 后累加，读流量也减半。
#include "kernel_operator.h"
#include "beam_lse_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t kChunk = 8192;   // 每块元素数（32KB fp32 / 16KB bf16）
constexpr float kNegInf = -3.4e38f;   // 内部「无有效 max」哨兵（有限值）
constexpr float kInf = __builtin_inff();  // 输出用真 inf：调用方按 isfinite 判定
}  // namespace

extern "C" __global__ __aicore__ void beam_lse(GM_ADDR logits, GM_ADDR lse,
                                               GM_ADDR workspace, GM_ADDR tiling)
{
    // 纯向量规约（无 cube）：显式 AIV_ONLY，host 开满 40 个 vector 核
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(BeamLseTilingData);
    GET_TILING_DATA(tilingData, tiling);

    const int32_t rows = static_cast<int32_t>(tilingData.rows);
    const int32_t vocab = static_cast<int32_t>(tilingData.vocab);
    const int32_t blocks = static_cast<int32_t>(GetBlockNum());
    const int32_t blk = static_cast<int32_t>(GetBlockIdx());
    const bool isBf16 = tilingData.isBf16 != 0;

    GlobalTensor<float> xGm;
    GlobalTensor<bfloat16_t> xbGm;
    GlobalTensor<float> lseGm;
    if (isBf16) {
        xbGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(logits));
    } else {
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(logits));
    }
    lseGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(lse));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQ;    // fp32 通道
    TQue<QuePosition::VECIN, 2> inQb;   // bf16 通道
    TBuf<TPosition::VECCALC> accBuf;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> redBuf;
    if (g_coreType != AIC) {
        if (isBf16) {
            pipe.InitBuffer(inQb, 2, kChunk * sizeof(bfloat16_t));
        } else {
            pipe.InitBuffer(inQ, 2, kChunk * sizeof(float));
        }
        pipe.InitBuffer(accBuf, kChunk * sizeof(float));
        pipe.InitBuffer(workBuf, kChunk * sizeof(float));
        pipe.InitBuffer(redBuf, 8 * sizeof(float));
    }

    const int32_t nChunk = (vocab + kChunk - 1) / kChunk;
    for (int32_t r = blk; r < rows; r += blocks) {
        const int64_t base = static_cast<int64_t>(r) * vocab;
        LocalTensor<float> acc = accBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> red = redBuf.Get<float>();

        // ---------------- pass 1：向量累加行 max ----------------
        Duplicate(acc, kNegInf, kChunk);
        for (int32_t c = 0; c < nChunk; ++c) {
            const int32_t off = c * kChunk;
            const int32_t n = (vocab - off < kChunk) ? (vocab - off) : kChunk;
            if (isBf16) {
                LocalTensor<bfloat16_t> tb = inQb.AllocTensor<bfloat16_t>();
                DataCopy(tb, xbGm[base + off], n);
                inQb.EnQue(tb);
                tb = inQb.DeQue<bfloat16_t>();
                Cast(work, tb, RoundMode::CAST_NONE, n);
                inQb.FreeTensor(tb);
                Max(acc, acc, work, n);
            } else {
                LocalTensor<float> t = inQ.AllocTensor<float>();
                DataCopy(t, xGm[base + off], n);
                inQ.EnQue(t);
                t = inQ.DeQue<float>();
                Max(acc, acc, t, n);
                inQ.FreeTensor(t);
            }
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        ReduceMax(red, acc, work, kChunk);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float m = red.GetValue(0);

        // ---------------- pass 2：sum(exp(x - m)) ----------------
        // 退化行（全 -inf / 含 +inf / 求和非法）统一输出 -inf，与生产
        // where(isfinite) 语义一致；不能用 kNegInf（有限值会被判成有效）。
        float lseVal = -kInf;
        if (m > kNegInf) {
            Duplicate(acc, 0.0f, kChunk);
            for (int32_t c = 0; c < nChunk; ++c) {
                const int32_t off = c * kChunk;
                const int32_t n = (vocab - off < kChunk) ? (vocab - off) : kChunk;
                if (isBf16) {
                    LocalTensor<bfloat16_t> tb = inQb.AllocTensor<bfloat16_t>();
                    DataCopy(tb, xbGm[base + off], n);
                    inQb.EnQue(tb);
                    tb = inQb.DeQue<bfloat16_t>();
                    Cast(work, tb, RoundMode::CAST_NONE, n);
                    inQb.FreeTensor(tb);
                    Adds(work, work, -m, n);
                    Exp(work, work, n);
                    Add(acc, acc, work, n);
                } else {
                    LocalTensor<float> t = inQ.AllocTensor<float>();
                    DataCopy(t, xGm[base + off], n);
                    inQ.EnQue(t);
                    t = inQ.DeQue<float>();
                    Adds(t, t, -m, n);
                    Exp(t, t, n);
                    Add(acc, acc, t, n);
                    inQ.FreeTensor(t);
                }
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            ReduceSum(red, acc, work, kChunk);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const float s = red.GetValue(0);
            if (s > 0.0f && s < 3.0e38f) {
                // 标量没有 log()：借向量 Log 在 8 元素上算（一次只多几条指令）
                red.SetValue(0, s);
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                Log(red, red, 8);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                lseVal = m + red.GetValue(0);
            }
        }
        // 按 [rows, 8] 对齐写（首列有效，其余 0），避免逐行 4B 标量写
        for (int32_t j = 0; j < 8; ++j) {
            red.SetValue(j, (j == 0) ? lseVal : 0.0f);
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopy(lseGm[static_cast<int64_t>(r) * 8], red, 8);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
