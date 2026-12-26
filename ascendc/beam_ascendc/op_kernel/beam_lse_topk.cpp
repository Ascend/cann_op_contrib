// BeamLseTopk：逐行完整词表 LSE + top-k（一次 kernel 内完成，替换
// torch.logsumexp + torch.topk 两步整表操作）。
//
// 每行两趟：
//   pass1 求行 max，同时用「块 max 门控 + argmax 提取」维护 top-k 候选
//         （块 max 打不进当前第 k 名就整块跳过；命中块按需 argmax，取到阈值以下即停）；
//   pass2 求 sum(exp(x - max))（向量累加器，整行只做一次标量 reduce）。
// 收尾 lp = v - (max + log(sum))；全 -inf / 非有限行收敛为 -inf（对齐生产 where(isfinite) 语义）。
// tie 规则：值降序、下标升序。
#include "kernel_operator.h"
#include "beam_lse_topk_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t kChunk = 8192;   // 每块元素数（32KB fp32）；实测降到 2048 会使 pass1 多出 ~90us
constexpr int32_t kMaxK = 8;
constexpr int32_t kMaxChunks = 64; // 支持 vocab <= 524288
constexpr float kNegInf = -3.4e38f;
}  // namespace

extern "C" __global__ __aicore__ void beam_lse_topk(GM_ADDR logits, GM_ADDR lp, GM_ADDR idx,
                                                    GM_ADDR lse, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(BeamLseTopkTilingData);
    GET_TILING_DATA(tilingData, tiling);

    const int32_t rows = static_cast<int32_t>(tilingData.rows);
    const int32_t vocab = static_cast<int32_t>(tilingData.vocab);
    const int32_t k = static_cast<int32_t>(tilingData.k);
    const int32_t blocks = static_cast<int32_t>(GetBlockNum());
    const int32_t blk = static_cast<int32_t>(GetBlockIdx());
    const bool isBf16 = tilingData.isBf16 != 0;

    GlobalTensor<float> xGm;
    GlobalTensor<bfloat16_t> xbGm;
    GlobalTensor<float> lpGm;
    GlobalTensor<int32_t> idxGm;
    GlobalTensor<float> lseGm;
    if (isBf16) {
        xbGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(logits));
    } else {
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(logits));
    }
    lpGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(lp));
    idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(idx));
    lseGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(lse));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQ;
    TQue<QuePosition::VECIN, 2> inQb;
    TBuf<TPosition::VECCALC> chunkBuf;
    TBuf<TPosition::VECCALC> sumVecBuf;
    TBuf<TPosition::VECCALC> redBuf;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> outBuf;
    TBuf<TPosition::VECCALC> cmaxBuf;
    if (g_coreType != AIC) {
        if (isBf16) {
            pipe.InitBuffer(inQb, 2, kChunk * sizeof(bfloat16_t));
            pipe.InitBuffer(chunkBuf, kChunk * sizeof(float));
        } else {
            pipe.InitBuffer(inQ, 2, kChunk * sizeof(float));
        }
        pipe.InitBuffer(sumVecBuf, kChunk * sizeof(float));
        pipe.InitBuffer(redBuf, 8 * sizeof(float));
        pipe.InitBuffer(workBuf, kChunk * sizeof(float));
        pipe.InitBuffer(outBuf, 3 * kMaxK * sizeof(float));
        pipe.InitBuffer(cmaxBuf, (kMaxChunks * 8 + 8) * sizeof(float));
    }

    for (int32_t r = blk; r < rows; r += blocks) {
        const int64_t base = static_cast<int64_t>(r) * vocab;
        LocalTensor<float> red = redBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> outLp = outBuf.Get<float>();
        LocalTensor<int32_t> outIdx = outLp.ReinterpretCast<int32_t>()[kMaxK];
        LocalTensor<float> outLse = outBuf.Get<float>()[2 * kMaxK];

        // ---------------- pass 1：行 max + top-k 候选 + 单趟 exp 和 ----------------
        const int32_t nChunk = (vocab + kChunk - 1) / kChunk;
        float mrun = kNegInf;
        LocalTensor<float> cmax = cmaxBuf.Get<float>();
        LocalTensor<int32_t> cmaxI = cmax.ReinterpretCast<int32_t>();
        LocalTensor<float> sv = sumVecBuf.Get<float>();
        Duplicate(sv, 0.0f, kChunk);
        // 1a) 每块只做一次 ReduceMax 写入 cmax[c*8]，不做标量同步（一次读完）。
        // 双缓冲（TQue depth=2）：先预取下一块（MTE2）再处理当前块（V），隐藏搬运延迟。
        // 同时在同趟累加 sum(exp(x))：正常 logits 范围内（[-60, 80]）省掉第二趟整表读。
        if (isBf16) {
            {
                LocalTensor<bfloat16_t> tb = inQb.AllocTensor<bfloat16_t>();
                DataCopy(tb, xbGm[base], (vocab < kChunk) ? vocab : kChunk);
                inQb.EnQue(tb);
            }
            for (int32_t c = 0; c < nChunk; ++c) {
                if (c + 1 < nChunk) {
                    const int32_t o = (c + 1) * kChunk;
                    const int32_t nn = (vocab - o < kChunk) ? (vocab - o) : kChunk;
                    LocalTensor<bfloat16_t> tb = inQb.AllocTensor<bfloat16_t>();
                    DataCopy(tb, xbGm[base + o], nn);
                    inQb.EnQue(tb);
                }
                const int32_t off = c * kChunk;
                const int32_t n = (vocab - off < kChunk) ? (vocab - off) : kChunk;
                LocalTensor<bfloat16_t> tb = inQb.DeQue<bfloat16_t>();
                LocalTensor<float> t = chunkBuf.Get<float>();
                Cast(t, tb, RoundMode::CAST_NONE, n);
                inQb.FreeTensor(tb);
                ReduceMax(cmax[c * 8], t, work, n, true);
                Exp(t, t, n);
                Add(sv, sv, t, n);
            }
        } else {
            {
                LocalTensor<float> t = inQ.AllocTensor<float>();
                DataCopy(t, xGm[base], (vocab < kChunk) ? vocab : kChunk);
                inQ.EnQue(t);
            }
            for (int32_t c = 0; c < nChunk; ++c) {
                if (c + 1 < nChunk) {
                    const int32_t o = (c + 1) * kChunk;
                    const int32_t nn = (vocab - o < kChunk) ? (vocab - o) : kChunk;
                    LocalTensor<float> t = inQ.AllocTensor<float>();
                    DataCopy(t, xGm[base + o], nn);
                    inQ.EnQue(t);
                }
                const int32_t off = c * kChunk;
                const int32_t n = (vocab - off < kChunk) ? (vocab - off) : kChunk;
                LocalTensor<float> t = inQ.DeQue<float>();
                ReduceMax(cmax[c * 8], t, work, n, true);
                Exp(t, t, n);
                Add(sv, sv, t, n);
                inQ.FreeTensor(t);
            }
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (int32_t c = 0; c < nChunk; ++c) {
            const float cm = cmax.GetValue(c * 8);
            if (cm > mrun) {
                mrun = cm;
            }
        }
        // 1b) 按块 max 降序处理候选块（块内 argmax 提取，取到阈值以下即停）；
        //     tie 规则（值降序、下标升序）：等值块仅当块起始下标 < 当前第 k 名
        //     下标时才可能翻盘，否则直接停。
        //     候选/块 max 全部在标量数组里排序，避免每次比较都走 UB GetValue/
        //     SetValue（每次 ~100ns，原实现逐块逐次读写是 pass1b 的主要开销）。
        float cv[kMaxK];
        int32_t ci[kMaxK];
        for (int32_t j = 0; j < kMaxK; ++j) {
            cv[j] = kNegInf;
            ci[j] = -1;
        }
        if (tilingData.skip1b == 0) {
            bool refined[kMaxChunks];
            float cmV[kMaxChunks];
            int32_t cmI[kMaxChunks];
            int32_t candList[kMaxChunks];
            int32_t candCount = 0;
            for (int32_t c = 0; c < nChunk; ++c) {
                cmV[c] = cmax.GetValue(c * 8);
                cmI[c] = cmaxI.GetValue(c * 8 + 1);
                refined[c] = false;
            }
            // 1b-0) 用 pass1 已得的每块 (max, argmax) 直接初始化 top-k 候选：
            //       块的 argmax 进不了当前第 k 名，则块内其余元素更不可能进。
            for (int32_t c = 0; c < nChunk; ++c) {
                const float v = cmV[c];
                const int32_t gi = cmI[c] + c * kChunk;
                const float kth = cv[k - 1];
                const int32_t kth_i = ci[k - 1];
                if (!((v > kth) || (v == kth && gi < kth_i))) {
                    continue;
                }
                int32_t pos = k - 1;
                while (pos > 0) {
                    const float pv = cv[pos - 1];
                    const int32_t pi = ci[pos - 1];
                    if (!((pv < v) || (pv == v && pi > gi))) {
                        break;
                    }
                    cv[pos] = pv;
                    ci[pos] = pi;
                    --pos;
                }
                cv[pos] = v;
                ci[pos] = gi;
                candList[candCount++] = c;
            }
            // 1b-1) 只对进榜块做块内二次提取：屏蔽已计入的 argmax 后再取下一个，
            //       多数块 1 次 ReduceMax 即低于阈值（原实现每块 2 次、首块 k 次）。
            for (int32_t pick = 0; pick < candCount; ++pick) {
                int32_t best = -1;
                float bv = kNegInf;
                for (int32_t cc = 0; cc < candCount; ++cc) {
                    const int32_t c = candList[cc];
                    if (refined[c]) {
                        continue;
                    }
                    if (cmV[c] > bv) {
                        bv = cmV[c];
                        best = c;
                    }
                }
                if (best < 0) {
                    break;
                }
                refined[best] = true;
                if (bv < cv[k - 1]) {
                    break;
                }
                const int32_t off = best * kChunk;
                const int32_t n = (vocab - off < kChunk) ? (vocab - off) : kChunk;
                LocalTensor<float> t;
                if (isBf16) {
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                    LocalTensor<bfloat16_t> tb = inQb.AllocTensor<bfloat16_t>();
                    DataCopy(tb, xbGm[base + off], n);
                    inQb.EnQue(tb);
                    tb = inQb.DeQue<bfloat16_t>();
                    t = chunkBuf.Get<float>();
                    Cast(t, tb, RoundMode::CAST_NONE, n);
                    inQb.FreeTensor(tb);
                } else {
                    t = inQ.AllocTensor<float>();
                    DataCopy(t, xGm[base + off], n);
                    inQ.EnQue(t);
                    t = inQ.DeQue<float>();
                }
                const int32_t local_idx = cmI[best];
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                t.SetValue(local_idx, kNegInf);
                for (int32_t j = 0; j < k; ++j) {
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                    ReduceMax(red, t, work, n, true);
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    const float v = red.GetValue(0);
                    const int32_t li = red.ReinterpretCast<int32_t>().GetValue(1);
                    const int32_t gi = li + off;
                    const float kth = cv[k - 1];
                    const int32_t kth_i = ci[k - 1];
                    if (!((v > kth) || (v == kth && gi < kth_i))) {
                        break;
                    }
                    int32_t pos = k - 1;
                    while (pos > 0) {
                        const float pv = cv[pos - 1];
                        const int32_t pi = ci[pos - 1];
                        if (!((pv < v) || (pv == v && pi > gi))) {
                            break;
                        }
                        cv[pos] = pv;
                        ci[pos] = pi;
                        --pos;
                    }
                    cv[pos] = v;
                    ci[pos] = gi;
                    t.SetValue(li, kNegInf);
                }
                if (!isBf16) {
                    inQ.FreeTensor(t);
                }
            }
        }  // end skip1b guard

        // ---------------- lse ----------------
        // 正常范围（max in [-60, 60]）直接用 pass1 同趟累加的 sum(exp(x))；
        // 极端 logits 或溢出/下溢时回退两趟 sum(exp(x - max))。
        float lseVal = kNegInf;
        if (mrun > kNegInf) {
            bool used_fast = (mrun <= 60.0f && mrun >= -60.0f);
            bool need_two = !used_fast;
            float s = 0.0f;
            if (!need_two) {
                ReduceSum(red, sv, work, kChunk);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                s = red.GetValue(0);
                if (!(s > 0.0f && s < 3.0e38f)) {
                    need_two = true;
                }
            }
            if (need_two) {
                Duplicate(sv, 0.0f, kChunk);
                if (isBf16) {
                    {
                        LocalTensor<bfloat16_t> tb = inQb.AllocTensor<bfloat16_t>();
                        DataCopy(tb, xbGm[base], (vocab < kChunk) ? vocab : kChunk);
                        inQb.EnQue(tb);
                    }
                    for (int32_t c = 0; c < nChunk; ++c) {
                        if (c + 1 < nChunk) {
                            const int32_t o = (c + 1) * kChunk;
                            const int32_t nn =
                                (vocab - o < kChunk) ? (vocab - o) : kChunk;
                            LocalTensor<bfloat16_t> tb =
                                inQb.AllocTensor<bfloat16_t>();
                            DataCopy(tb, xbGm[base + o], nn);
                            inQb.EnQue(tb);
                        }
                        const int32_t off = c * kChunk;
                        const int32_t n =
                            (vocab - off < kChunk) ? (vocab - off) : kChunk;
                        LocalTensor<bfloat16_t> tb = inQb.DeQue<bfloat16_t>();
                        LocalTensor<float> t = chunkBuf.Get<float>();
                        Cast(t, tb, RoundMode::CAST_NONE, n);
                        inQb.FreeTensor(tb);
                        Adds(t, t, -mrun, n);
                        Exp(t, t, n);
                        Add(sv, sv, t, n);
                    }
                } else {
                    {
                        LocalTensor<float> t = inQ.AllocTensor<float>();
                        DataCopy(t, xGm[base], (vocab < kChunk) ? vocab : kChunk);
                        inQ.EnQue(t);
                    }
                    for (int32_t c = 0; c < nChunk; ++c) {
                        if (c + 1 < nChunk) {
                            const int32_t o = (c + 1) * kChunk;
                            const int32_t nn =
                                (vocab - o < kChunk) ? (vocab - o) : kChunk;
                            LocalTensor<float> t = inQ.AllocTensor<float>();
                            DataCopy(t, xGm[base + o], nn);
                            inQ.EnQue(t);
                        }
                        const int32_t off = c * kChunk;
                        const int32_t n =
                            (vocab - off < kChunk) ? (vocab - off) : kChunk;
                        LocalTensor<float> t = inQ.DeQue<float>();
                        Adds(t, t, -mrun, n);
                        Exp(t, t, n);
                        Add(sv, sv, t, n);
                        inQ.FreeTensor(t);
                    }
                }
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                ReduceSum(red, sv, work, kChunk);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                s = red.GetValue(0);
                used_fast = false;
            }
            if (s > 0.0f && s < 3.0e38f) {
                // 标量没有 log()：借向量 Log 在 8 元素上算（一次只多几条指令）
                outLp.SetValue(0, s);
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                Log(outLp, outLp, kMaxK);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                const float ls = outLp.GetValue(0);
                lseVal = used_fast ? ls : (mrun + ls);
            }
        }
        if (!(lseVal > kNegInf)) {
            lseVal = kNegInf;
        }
        // lse 也按 [rows, kMaxK] 对齐写（首列有效，其余 0），避免逐行 4B 标量写
        for (int32_t j = 0; j < kMaxK; ++j) {
            outLse.SetValue(j, (j == 0) ? lseVal : 0.0f);
        }

        // ---------------- 输出：lp = v - lse ----------------
        for (int32_t j = 0; j < kMaxK; ++j) {
            const float v = cv[j];
            outLp.SetValue(j, (v <= kNegInf) ? kNegInf : (v - lseVal));
            outIdx.SetValue(j, ci[j]);
        }

        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopy(lpGm[static_cast<int64_t>(r) * k], outLp, kMaxK);
        DataCopy(idxGm[static_cast<int64_t>(r) * k], outIdx, kMaxK);
        DataCopy(lseGm[static_cast<int64_t>(r) * k], outLse, kMaxK);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
