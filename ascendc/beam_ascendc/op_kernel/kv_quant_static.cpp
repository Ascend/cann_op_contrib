// KvQuantStatic：静态 per-channel scale 的 KV int8 量化 + 按 slot 散射写 cache
// （纯向量 AIV_ONLY）。
//
// 支持两种输入形态（tiling 按形状自动区分）：
//   1) 单层 2D：k_tmp/v_tmp [rows, W]，k_cache/v_cache [slots, W]，inv [W]
//   2) 多层 3D：k_tmp/v_tmp [layers, cap, W]，k_cache/v_cache [layers, slots, W]，
//      inv [layers, W]；slots [rows] 各层共享。prefill 把 28 层暂存一次性量化，
//      只发一次算子（避免逐层 aclnn GetWorkspaceSize 的 host 开销）。
// 每块（AIV 核）处理连续的一段 (layer, row)，按 kChunk 行成块搬运/计算，
// 输出按 slots 的连续/等差 run 合并成一条 DataCopy，降低小 DMA 次数。
// per-channel（head, dim）静态 scale 已按标定 amax 取倒数，把 K/V 压到 [-127,127]：
//   K_int8 = round(k_inv[ch] * K), V_int8 = round(v_inv[ch] * V)
// clamp 防标定外异常值（int8 转换在越界时会回绕）；dummy 输出仅用于满足 OpDef。
//
// 性能要点（prefill 28 层 × 3k 行 ≈ 539MB 流量）：
//   - in/out 双缓冲：MTE2 预取下一 chunk、MTE3 写上一 chunk 与当前向量计算重叠；
//   - slots 按层段一次载入 UB，StoreRows 走 UB GetValue，消除逐行 scalar GM 读；
//   - inv 表按段加载（3D 每层一次，1D 只加载一次）。
#include "kernel_operator.h"
#include "kv_quant_static_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t kW = 8 * 128;   // 每 token 元素数（KVH*D）
constexpr int32_t kChunk = 4;     // 每次处理的行数（4×1024）
constexpr int32_t kRowBlk = kW / 32;  // int8 每 token 32 个 32B 块
constexpr int32_t kMaxSlotsUb = 4096;  // slots UB 缓存最大行数（32KB int64）

// 把 UB 中 [n][W] 的 int8 结果按 slotsL[rowOff..rowOff+n) 写入 cache 对应层。
// 相邻 slot 连续（步长 1）或等差（步长 d≤64）时合并为一条带 stride 的 DataCopy。
template <typename SlotT>
__aicore__ inline void StoreRows(const LocalTensor<int8_t>& out,
                                 const GlobalTensor<int8_t>& cacheGm,
                                 const LocalTensor<SlotT>& slotsL,
                                 int64_t cacheBase, int32_t rowOff, int32_t n)
{
    int32_t r = 0;
    while (r < n) {
        const int64_t slot = static_cast<int64_t>(slotsL.GetValue(rowOff + r));
        if (slot < 0) {
            ++r;
            continue;
        }
        int32_t d = 1;
        if (r + 1 < n) {
            const int64_t s1 = static_cast<int64_t>(slotsL.GetValue(rowOff + r + 1));
            const int64_t d1 = s1 - slot;
            if (d1 > 0 && d1 <= 64) {
                d = static_cast<int32_t>(d1);
            }
        }
        int32_t run = 1;
        if (d == 1) {
            while (r + run < n &&
                   static_cast<int64_t>(slotsL.GetValue(rowOff + r + run)) == slot + run) {
                ++run;
            }
        } else {
            while (r + run < n &&
                   static_cast<int64_t>(slotsL.GetValue(rowOff + r + run)) ==
                       slot + static_cast<int64_t>(run) * d) {
                ++run;
            }
        }
        if (run == 1) {
            DataCopy(cacheGm[cacheBase + slot * kW], out[r * kW], kW);
        } else {
            DataCopyParams p;
            p.blockCount = static_cast<uint16_t>(run);
            p.blockLen = static_cast<uint16_t>(kRowBlk);
            p.srcStride = 0;
            p.dstStride = static_cast<uint16_t>((d - 1) * kRowBlk);
            DataCopy(cacheGm[cacheBase + slot * kW], out[r * kW], p);
        }
        r += run;
    }
}

template <typename SlotT>
__aicore__ inline void RunQuant(GM_ADDR kTmp, GM_ADDR vTmp, GM_ADDR slots,
                                GM_ADDR kCache, GM_ADDR vCache, GM_ADDR kInv,
                                GM_ADDR vInv, const KvQuantStaticTilingData& td,
                                int32_t blk)
{
    const int32_t layers = static_cast<int32_t>(td.layers);
    const int32_t cap = static_cast<int32_t>(td.cap);
    const int32_t rows = static_cast<int32_t>(td.rows);
    const int32_t cacheSlots = static_cast<int32_t>(td.cacheSlots);
    const int32_t invStride = static_cast<int32_t>(td.invStride);
    const int32_t blocks = static_cast<int32_t>(GetBlockNum());
    if (layers <= 0 || rows <= 0) {
        return;
    }
    const int64_t total = static_cast<int64_t>(layers) * rows;
    const int64_t per = (total + blocks - 1) / blocks;
    const int64_t start = static_cast<int64_t>(blk) * per;
    if (start >= total) {
        return;
    }
    int64_t end = start + per;
    if (end > total) {
        end = total;
    }

    GlobalTensor<bfloat16_t> kTmpGm;
    GlobalTensor<bfloat16_t> vTmpGm;
    GlobalTensor<SlotT> slotsGm;
    GlobalTensor<int8_t> kCacheGm;
    GlobalTensor<int8_t> vCacheGm;
    GlobalTensor<float> kInvGm;
    GlobalTensor<float> vInvGm;
    kTmpGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kTmp));
    vTmpGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(vTmp));
    slotsGm.SetGlobalBuffer(reinterpret_cast<__gm__ SlotT *>(slots));
    kCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(kCache));
    vCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(vCache));
    kInvGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(kInv));
    vInvGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(vInv));

    TPipe pipe;
    TBuf<TPosition::VECCALC> inKBuf0, inKBuf1, inVBuf0, inVBuf1;
    TBuf<TPosition::VECCALC> outKBuf0, outKBuf1, outVBuf0, outVBuf1;
    TBuf<TPosition::VECCALC> kfBuf, vfBuf, khBuf, vhBuf;
    TBuf<TPosition::VECCALC> kInvBuf, vInvBuf, slotsBuf;
    const int32_t chunkBytes = kChunk * kW * static_cast<int32_t>(sizeof(bfloat16_t));
    const int32_t outBytes = kChunk * kW;
    const int32_t fBytes = kChunk * kW * static_cast<int32_t>(sizeof(float));
    const int32_t hBytes = kChunk * kW * static_cast<int32_t>(sizeof(half));
    pipe.InitBuffer(inKBuf0, chunkBytes);
    pipe.InitBuffer(inKBuf1, chunkBytes);
    pipe.InitBuffer(inVBuf0, chunkBytes);
    pipe.InitBuffer(inVBuf1, chunkBytes);
    pipe.InitBuffer(outKBuf0, outBytes);
    pipe.InitBuffer(outKBuf1, outBytes);
    pipe.InitBuffer(outVBuf0, outBytes);
    pipe.InitBuffer(outVBuf1, outBytes);
    pipe.InitBuffer(kfBuf, fBytes);
    pipe.InitBuffer(vfBuf, fBytes);
    pipe.InitBuffer(khBuf, hBytes);
    pipe.InitBuffer(vhBuf, hBytes);
    pipe.InitBuffer(kInvBuf, fBytes);
    pipe.InitBuffer(vInvBuf, fBytes);
    pipe.InitBuffer(slotsBuf, kMaxSlotsUb * static_cast<int32_t>(sizeof(int64_t)));

    LocalTensor<bfloat16_t> inK0 = inKBuf0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> inK1 = inKBuf1.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> inV0 = inVBuf0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> inV1 = inVBuf1.Get<bfloat16_t>();
    LocalTensor<int8_t> outK0 = outKBuf0.Get<int8_t>();
    LocalTensor<int8_t> outK1 = outKBuf1.Get<int8_t>();
    LocalTensor<int8_t> outV0 = outVBuf0.Get<int8_t>();
    LocalTensor<int8_t> outV1 = outVBuf1.Get<int8_t>();
    LocalTensor<float> kf = kfBuf.Get<float>();
    LocalTensor<float> vf = vfBuf.Get<float>();
    LocalTensor<half> kh = khBuf.Get<half>();
    LocalTensor<half> vh = vhBuf.Get<half>();
    LocalTensor<float> kInvL = kInvBuf.Get<float>();
    LocalTensor<float> vInvL = vInvBuf.Get<float>();
    LocalTensor<SlotT> slotsL = slotsBuf.Get<SlotT>();

    int64_t idx = start;
    bool invLoaded = false;
    while (idx < end) {
        const int32_t layer = static_cast<int32_t>(idx / rows);
        const int32_t row0 = static_cast<int32_t>(idx - static_cast<int64_t>(layer) * rows);
        int64_t segEnd = static_cast<int64_t>(layer + 1) * rows;
        if (segEnd > end) {
            segEnd = end;
        }
        int32_t segRows = static_cast<int32_t>(segEnd - idx);
        if (segRows > kMaxSlotsUb) {
            segRows = kMaxSlotsUb;
        }
        const int64_t invBase = (invStride > 0) ? static_cast<int64_t>(layer) * invStride : 0;
        if (!invLoaded || invStride > 0) {
            // 覆盖 inv 前等上一段 V 读完旧 scale（V 管线和 MTE2 不同步）
            if (invLoaded) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            }
            // 复制 kChunk 份，Mul 按 [n][W] 逐元素直接乘（无需广播指令）
            for (int32_t r = 0; r < kChunk; ++r) {
                DataCopy(kInvL[r * kW], kInvGm[invBase], kW);
                DataCopy(vInvL[r * kW], vInvGm[invBase], kW);
            }
            invLoaded = true;
        }

        // 本层段 slots 一次载入 UB（后续 StoreRows 全走 UB 标量读）
        DataCopyExtParams ext{1, static_cast<uint32_t>(segRows * sizeof(SlotT)), 0, 0, 0};
        DataCopyPadExtParams<SlotT> pad{false, 0, 0, 0};
        DataCopyPad(slotsL, slotsGm[row0], ext, pad);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        const int32_t nChunks = (segRows + kChunk - 1) / kChunk;
        {
            // 预取 chunk 0 到槽 0
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            const int32_t n0 = (segRows < kChunk) ? segRows : kChunk;
            const int64_t rowAbs0 = static_cast<int64_t>(layer) * cap + row0;
            DataCopy(inK0, kTmpGm[rowAbs0 * kW], n0 * kW);
            DataCopy(inV0, vTmpGm[rowAbs0 * kW], n0 * kW);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        for (int32_t ci = 0; ci < nChunks; ++ci) {
            const int32_t t = ci * kChunk;
            const int32_t n = (segRows - t < kChunk) ? (segRows - t) : kChunk;
            const bool curA = ((ci & 1) == 0);
            const event_t evP = curA ? EVENT_ID0 : EVENT_ID1;
            const event_t evQ = curA ? EVENT_ID1 : EVENT_ID0;
            if (ci + 1 < nChunks) {
                const int32_t tN = (ci + 1) * kChunk;
                const int32_t nN = (segRows - tN < kChunk) ? (segRows - tN) : kChunk;
                const int64_t rowAbsN = static_cast<int64_t>(layer) * cap + row0 + tN;
                WaitFlag<HardEvent::V_MTE2>(evQ);
                if (curA) {
                    DataCopy(inK1, kTmpGm[rowAbsN * kW], nN * kW);
                    DataCopy(inV1, vTmpGm[rowAbsN * kW], nN * kW);
                } else {
                    DataCopy(inK0, kTmpGm[rowAbsN * kW], nN * kW);
                    DataCopy(inV0, vTmpGm[rowAbsN * kW], nN * kW);
                }
                SetFlag<HardEvent::MTE2_V>(evQ);
            }
            LocalTensor<bfloat16_t> inKt = curA ? inK0 : inK1;
            LocalTensor<bfloat16_t> inVt = curA ? inV0 : inV1;
            LocalTensor<int8_t> outKt = curA ? outK0 : outK1;
            LocalTensor<int8_t> outVt = curA ? outV0 : outV1;
            WaitFlag<HardEvent::MTE2_V>(evP);
            Cast(kf, inKt, RoundMode::CAST_NONE, n * kW);
            Cast(vf, inVt, RoundMode::CAST_NONE, n * kW);
            SetFlag<HardEvent::V_MTE2>(evP);
            Mul(kf, kf, kInvL, n * kW);
            Mul(vf, vf, vInvL, n * kW);
            Maxs(kf, kf, -127.0f, n * kW);
            Mins(kf, kf, 127.0f, n * kW);
            Maxs(vf, vf, -127.0f, n * kW);
            Mins(vf, vf, 127.0f, n * kW);
            Cast(kh, kf, RoundMode::CAST_RINT, n * kW);
            Cast(vh, vf, RoundMode::CAST_RINT, n * kW);
            WaitFlag<HardEvent::MTE3_V>(evP);
            Cast(outKt, kh, RoundMode::CAST_RINT, n * kW);
            Cast(outVt, vh, RoundMode::CAST_RINT, n * kW);
            SetFlag<HardEvent::V_MTE3>(evP);
            WaitFlag<HardEvent::V_MTE3>(evP);
            const int64_t cacheBase =
                static_cast<int64_t>(layer) * cacheSlots * kW;
            StoreRows<SlotT>(outKt, kCacheGm, slotsL, cacheBase, t, n);
            StoreRows<SlotT>(outVt, vCacheGm, slotsL, cacheBase, t, n);
            SetFlag<HardEvent::MTE3_V>(evP);
        }
        // 消费循环末尾多出的挂起标志，保证下一段/下一层复用缓冲安全
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        idx += segRows;
    }
}
}  // namespace

extern "C" __global__ __aicore__ void kv_quant_static(GM_ADDR kTmp, GM_ADDR vTmp,
                                                      GM_ADDR slots, GM_ADDR kCache,
                                                      GM_ADDR vCache, GM_ADDR kInv,
                                                      GM_ADDR vInv, GM_ADDR dummy,
                                                      GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(KvQuantStaticTilingData);
    GET_TILING_DATA(tilingData, tiling);
    const int32_t blk = static_cast<int32_t>(GetBlockIdx());
    if (tilingData.slotI64 != 0) {
        RunQuant<int64_t>(kTmp, vTmp, slots, kCache, vCache, kInv, vInv, tilingData, blk);
    } else {
        RunQuant<int32_t>(kTmp, vTmp, slots, kCache, vCache, kInv, vInv, tilingData, blk);
    }
}
