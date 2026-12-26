// LmHeadChunkTopk：lm_head 按词表分块 GEMM 后的流式 epilogue。
//
// 每个 AIV block 负责若干行，在单次调用内扫描本块 logits_chunk[rows, chunk]：
//   - 第一趟（无标量同步）：双缓冲载入子块 -> Cast fp32 -> ReduceMax 记录块
//     max/argmax -> Exp(x) 原地 -> Add 累加到 8192 宽向量和 sv；
//   - 一趟结束只做一次 V_S 同步，读块 max/argmax 做 top-k 候选门控；
//   - 仅对能进当前第 k 名的候选子块重新载入并屏蔽 argmax 做 ReduceMax 细化
//     （多数子块直接跳过）；
//   - 直接累加 sum(exp(x)) 与现有 BeamLseTopk 快路径一致（Qwen3-0.6B logits
//     max≈18，处于安全范围 [-60,60]）；lse=log(s)。
// 跨块状态为单块 int32 [rows, 24]（[0..7]val fp32 位、[8..15]idx、[16]s fp32 位），
// 一次 DataCopy 读写，避免三张小表多次小 DMA。
// 首块（isFirst）不读 state；末块（isLast）算 lse 并写 out_lp/out_idx。
#include "kernel_operator.h"
#include "lm_head_chunk_topk_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t kSub = 8192;    // 每次载入 UB 的元素数（bf16 16KB / fp32 32KB）
constexpr int32_t kMaxK = 8;
constexpr int32_t kMaxSub = 32;   // 支持单块 <= 32*8192 = 262144 词表
constexpr int32_t kStateWords = 24;
constexpr float kNegInf = -3.4e38f;
}  // namespace

extern "C" __global__ __aicore__ void lm_head_chunk_topk(
    GM_ADDR logits, GM_ADDR state, GM_ADDR meta, GM_ADDR out_lp, GM_ADDR out_idx,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(LmHeadChunkTopkTilingData);
    GET_TILING_DATA(tilingData, tiling);

    const int32_t rows = static_cast<int32_t>(tilingData.rows);
    const int32_t chunk = static_cast<int32_t>(tilingData.chunk);
    const int32_t vocabOff = static_cast<int32_t>(tilingData.vocabOff);
    const int32_t k = static_cast<int32_t>(tilingData.k);
    const bool isFirst = tilingData.isFirst != 0;
    const bool isLast = tilingData.isLast != 0;
    const int32_t blocks = static_cast<int32_t>(tilingData.blocks);
    const int32_t blk = static_cast<int32_t>(GetBlockIdx());
    if (rows <= 0 || chunk <= 0 || k <= 0 || blk >= blocks) {
        return;
    }

    GlobalTensor<bfloat16_t> xGm;
    GlobalTensor<int32_t> stateGm, idxGm;
    GlobalTensor<float> lpGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(logits));
    stateGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(state));
    lpGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(out_lp));
    idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(out_idx));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQ;
    TBuf<TPosition::VECCALC> fBuf, svBuf, workBuf, redBuf, stateBuf, outBuf,
        tmpBuf, cmaxBuf;
    pipe.InitBuffer(inQ, 2, kSub * sizeof(bfloat16_t));  // 32KB
    pipe.InitBuffer(fBuf, kSub * sizeof(float));         // 32KB
    pipe.InitBuffer(svBuf, kSub * sizeof(float));        // 32KB
    pipe.InitBuffer(workBuf, kSub * sizeof(float));      // 32KB
    pipe.InitBuffer(redBuf, 16 * sizeof(float));
    pipe.InitBuffer(stateBuf, kStateWords * sizeof(float));
    pipe.InitBuffer(outBuf, 16 * sizeof(float));  // [0..7]lp  [8..15]idx
    pipe.InitBuffer(tmpBuf, 8 * sizeof(float));
    pipe.InitBuffer(cmaxBuf, kMaxSub * 8 * sizeof(float));

    LocalTensor<float> f = fBuf.Get<float>();
    LocalTensor<float> sv = svBuf.Get<float>();
    LocalTensor<float> work = workBuf.Get<float>();
    LocalTensor<float> red = redBuf.Get<float>();
    LocalTensor<int32_t> stI = stateBuf.Get<int32_t>();
    LocalTensor<float> st = stI.ReinterpretCast<float>();
    LocalTensor<float> outBase = outBuf.Get<float>();
    LocalTensor<int32_t> outBaseI = outBase.ReinterpretCast<int32_t>();
    LocalTensor<int32_t> outIdx = outBaseI[kMaxK];
    LocalTensor<float> outLp = outBase;
    LocalTensor<float> tmp = tmpBuf.Get<float>();
    LocalTensor<float> cmax = cmaxBuf.Get<float>();
    LocalTensor<int32_t> cmaxI = cmax.ReinterpretCast<int32_t>();

    const int32_t nSub = (chunk + kSub - 1) / kSub;
    if (nSub > kMaxSub) {
        return;
    }

    for (int32_t r = blk; r < rows; r += blocks) {
        float cv[kMaxK];
        int32_t ci[kMaxK];
        float s = 0.0f;
        if (isFirst) {
            for (int32_t j = 0; j < kMaxK; ++j) {
                cv[j] = kNegInf;
                ci[j] = -1;
            }
        } else {
            DataCopy(stI, stateGm[static_cast<int64_t>(r) * kStateWords], kStateWords);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            for (int32_t j = 0; j < kMaxK; ++j) {
                cv[j] = st.GetValue(j);
                ci[j] = stI.GetValue(kMaxK + j);
            }
            s = st.GetValue(2 * kMaxK);
        }
        Duplicate(sv, 0.0f, kSub);

        const int64_t rowBase = static_cast<int64_t>(r) * chunk;
        {
            const int32_t n0 = (chunk < kSub) ? chunk : kSub;
            LocalTensor<bfloat16_t> tb = inQ.AllocTensor<bfloat16_t>();
            DataCopy(tb, xGm[rowBase], n0);
            inQ.EnQue(tb);
        }
        // 第一趟：无标量同步，逐子块 Cast/ReduceMax(记录)/Exp/累加
        for (int32_t si = 0; si < nSub; ++si) {
            const int32_t off = si * kSub;
            const int32_t offN = off + kSub;
            if (offN < chunk) {
                const int32_t nn = (chunk - offN < kSub) ? (chunk - offN) : kSub;
                LocalTensor<bfloat16_t> tb = inQ.AllocTensor<bfloat16_t>();
                DataCopy(tb, xGm[rowBase + offN], nn);
                inQ.EnQue(tb);
            }
            const int32_t n = (chunk - off < kSub) ? (chunk - off) : kSub;
            LocalTensor<bfloat16_t> tb = inQ.DeQue<bfloat16_t>();
            Cast(f, tb, RoundMode::CAST_NONE, n);
            inQ.FreeTensor(tb);
            ReduceMax(cmax[si * 8], f, work, n, true);
            Exp(f, f, n);
            Add(sv, sv, f, n);
        }
        ReduceSum(red, sv, work, kSub);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        s += red.GetValue(0);

        // 第二趟：仅对候选子块重新载入并细化 top-k
        if (k == 1) {
            // k=1 快路径：首趟 ReduceMax 已给出各子块 max/argmax，直接比较即可。
            // 原通用路径会对候选子块重载+Cast+V_S 同步后再进 j 循环，而 k=1 时
            // j 循环首轮即 break，重载与同步纯属浪费（也无需屏蔽已选 argmax）。
            for (int32_t si = 0; si < nSub; ++si) {
                const float v = cmax.GetValue(si * 8);
                const int32_t li0 = cmaxI.GetValue(si * 8 + 1);
                const int32_t gcur = vocabOff + si * kSub + li0;
                if ((v > cv[0]) || (v == cv[0] && gcur < ci[0])) {
                    cv[0] = v;
                    ci[0] = gcur;
                }
            }
        } else
        for (int32_t si = 0; si < nSub; ++si) {
            const int32_t off = si * kSub;
            const int32_t n = (chunk - off < kSub) ? (chunk - off) : kSub;
            float v = cmax.GetValue(si * 8);
            const int32_t li0 = cmaxI.GetValue(si * 8 + 1);
            int32_t gcur = vocabOff + off + li0;
            float kth = cv[k - 1];
            int32_t kthI = ci[k - 1];
            if (!((v > kth) || (v == kth && gcur < kthI))) {
                continue;
            }
            {
                LocalTensor<bfloat16_t> tb = inQ.AllocTensor<bfloat16_t>();
                DataCopy(tb, xGm[rowBase + off], n);
                inQ.EnQue(tb);
            }
            {
                LocalTensor<bfloat16_t> tb = inQ.DeQue<bfloat16_t>();
                Cast(f, tb, RoundMode::CAST_NONE, n);
                inQ.FreeTensor(tb);
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            f.SetValue(li0, kNegInf);
            for (int32_t j = 0; j < k; ++j) {
                int32_t pos = k - 1;
                while (pos > 0) {
                    const float pv = cv[pos - 1];
                    const int32_t pi = ci[pos - 1];
                    if (!((pv < v) || (pv == v && pi > gcur))) {
                        break;
                    }
                    cv[pos] = pv;
                    ci[pos] = pi;
                    --pos;
                }
                cv[pos] = v;
                ci[pos] = gcur;
                if (j + 1 >= k) {
                    break;
                }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                ReduceMax(red, f, work, n, true);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                v = red.GetValue(0);
                const int32_t li = red.ReinterpretCast<int32_t>().GetValue(1);
                gcur = vocabOff + off + li;
                kth = cv[k - 1];
                kthI = ci[k - 1];
                if (!((v > kth) || (v == kth && gcur < kthI))) {
                    break;
                }
                f.SetValue(li, kNegInf);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }

        if (!isLast) {
            for (int32_t j = 0; j < kMaxK; ++j) {
                st.SetValue(j, cv[j]);
                stI.SetValue(kMaxK + j, ci[j]);
            }
            st.SetValue(2 * kMaxK, s);
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            DataCopy(stateGm[static_cast<int64_t>(r) * kStateWords], stI, kStateWords);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        } else {
            float lseVal = kNegInf;
            if (s > 0.0f && s < 3.0e38f) {
                tmp.SetValue(0, s);
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                Log(tmp, tmp, 8);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                const float ls = tmp.GetValue(0);
                if (ls > kNegInf) {
                    lseVal = ls;
                }
            }
            for (int32_t j = 0; j < kMaxK; ++j) {
                const float v = cv[j];
                outLp.SetValue(j, (v <= kNegInf) ? kNegInf : (v - lseVal));
                outIdx.SetValue(j, ci[j]);
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            DataCopy(lpGm[static_cast<int64_t>(r) * kMaxK], outLp, kMaxK);
            DataCopy(idxGm[static_cast<int64_t>(r) * kMaxK], outIdx, kMaxK);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
}
