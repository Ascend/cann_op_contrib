/*
 * FusedQkvRopeCache v4: grouped-token Ascend C prologue for qwen2 (no q/k
 * per-head RMSNorm) S3 replay.
 *
 * 与 v2 相同的双缓冲分组流水（组内 cos/sin 一次 Cast，每 token 一次
 * Cast(q+k fp32) 后分别 Rope Q(14 heads)/K(2 heads) 写入连续 qOut/kOut
 * 区；Q/K 整组各一次 MTE3 DataCopy，V 按 token 由 inBuf 直通）。
 *
 * v4 关键改进：S3 固定图 slot_map 恒为 `b*cache_len + slot_start + p`，
 * 由 Python 侧把 (slot_start, row_width, cache_len) 传入，核内用
 * 整数行/列推进代替逐 token GM 标量读（v2 的 21 次 GetValue 约 3~5us）；
 * 组边界天然对齐 batch 行，K/V slot 必然连续。未提供参数（slot_start<0）
 * 时回退 v2 的 slot tensor 读取路径，保持直接调用语义不变。
 */
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int32_t kEvMte2V0 = 0;
constexpr int32_t kEvMte2V1 = 1;
constexpr int32_t kEvVtoMte3 = 2;
constexpr int32_t kEvMte3V0 = 3;
constexpr int32_t kEvMte3V1 = 4;
constexpr int32_t kEvMte3Mte20 = 5;
constexpr int32_t kEvMte3Mte21 = 6;
}  // namespace

template <typename T, uint32_t kHeadDim>
class FusedQkvRopeCache {
public:
    static constexpr uint32_t kHalf = kHeadDim / 2;
    static constexpr uint32_t kBlocksPerRow = kHeadDim * sizeof(float) / 32;
    static constexpr uint32_t kMaxGroup = kHeadDim == 64 ? 8 : 4;

    __aicore__ inline FusedQkvRopeCache() {}

    __aicore__ inline void Init(GM_ADDR qkvGm, GM_ADDR cosGm, GM_ADDR sinGm,
                                GM_ADDR slotGm, GM_ADDR qOutGm,
                                GM_ADDR kCacheGm, GM_ADDR vCacheGm,
                                uint32_t numTokens, uint32_t numQueryHeads,
                                uint32_t numKVHeads, int64_t slotStart,
                                int64_t rowWidth, int64_t cacheLen,
                                float qScale = 1.0f)
    {
        qScale_ = qScale;
        numTokens_ = numTokens;
        numQueryHeads_ = numQueryHeads;
        numKVHeads_ = numKVHeads;
        totalHeads_ = numQueryHeads_ + 2 * numKVHeads_;
        qkvElems_ = totalHeads_ * kHeadDim;
        qElems_ = numQueryHeads_ * kHeadDim;
        kvElems_ = numKVHeads_ * kHeadDim;
        qkHeads_ = numQueryHeads_ + numKVHeads_;
        vOff_ = qkHeads_ * kHeadDim;
        slotStart_ = slotStart;
        rowWidth_ = rowWidth;
        cacheLen_ = cacheLen;
        useArith_ = slotStart >= 0 && rowWidth > 0 && cacheLen >= rowWidth;

        qkvGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(qkvGm));
        cosGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(cosGm));
        sinGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(sinGm));
        slotGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(slotGm));
        qOutGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(qOutGm));
        kCacheGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(kCacheGm));
        vCacheGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(vCacheGm));

        groupQkvElems_ = kMaxGroup * qkvElems_;
        groupCosElems_ = kMaxGroup * kHeadDim;
        inBytes_ = (groupQkvElems_ + 2 * groupCosElems_) * sizeof(T);
        outBytes_ = kMaxGroup * (qElems_ + kvElems_) * sizeof(T);

        pipe_.InitBuffer(inBuf_, 2 * inBytes_);
        pipe_.InitBuffer(outBuf_, 2 * outBytes_);
        pipe_.InitBuffer(yBuf_, qkHeads_ * kHeadDim * sizeof(float));
        pipe_.InitBuffer(yAllBuf_, groupQkvElems_ * sizeof(float));
        pipe_.InitBuffer(qFloatBuf_, kMaxGroup * qElems_ * sizeof(float));
        pipe_.InitBuffer(kFloatBuf_, kMaxGroup * kvElems_ * sizeof(float));
        pipe_.InitBuffer(t1Buf_, qElems_ * sizeof(float));
        pipe_.InitBuffer(t2Buf_, qElems_ * sizeof(float));
        pipe_.InitBuffer(cosBuf_, groupCosElems_ * sizeof(float));
        pipe_.InitBuffer(sinBuf_, groupCosElems_ * sizeof(float));
        pipe_.InitBuffer(sinNegBuf_, groupCosElems_ * sizeof(float));
        pipe_.InitBuffer(cosQBuf_, groupCosElems_ * sizeof(float));
        pipe_.InitBuffer(sinQBuf_, groupCosElems_ * sizeof(float));
        pipe_.InitBuffer(sinNegQBuf_, groupCosElems_ * sizeof(float));

        blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
        blockNum_ = static_cast<uint32_t>(GetBlockNum());
        if (blockNum_ == 0) {
            blockNum_ = 1;
        }
        perCore_ = (numTokens_ + blockNum_ - 1) / blockNum_;
        rowStart_ = blockIdx_ * perCore_;
        uint32_t rowEnd = rowStart_ + perCore_;
        rowEnd_ = rowEnd < numTokens_ ? rowEnd : numTokens_;
    }

    __aicore__ inline void Process()
    {
        if (rowStart_ >= rowEnd_) {
            return;
        }
        if (useArith_) {
            curRow_ = rowStart_ / static_cast<uint32_t>(rowWidth_);
            curCol_ = rowStart_ % static_cast<uint32_t>(rowWidth_);
        }
        uint32_t t = rowStart_;
        uint32_t nCur = 0;
        int32_t sCur = 0;
        NextGroup(t, nCur, sCur);
        CopyIn(0, t, nCur);
        SetFlag<HardEvent::MTE2_V>(kEvMte2V0);
        bool outBusy[2] = {false, false};
        bool inBusy[2] = {false, false};
        for (uint32_t gi = 0; t < rowEnd_; ++gi) {
            uint32_t cur = gi & 1U;
            uint32_t nxt = 1U - cur;
            uint32_t tNext = t + nCur;
            uint32_t nNext = 0;
            int32_t sNext = 0;
            if (tNext < rowEnd_) {
                NextGroup(tNext, nNext, sNext);
            }
            if (inBusy[nxt]) {
                WaitFlag<HardEvent::MTE3_MTE2>(
                    nxt == 0 ? kEvMte3Mte20 : kEvMte3Mte21);
                inBusy[nxt] = false;
            }
            if (outBusy[cur]) {
                WaitFlag<HardEvent::MTE3_V>(
                    cur == 0 ? kEvMte3V0 : kEvMte3V1);
                outBusy[cur] = false;
            }
            if (nNext) {
                CopyIn(nxt, tNext, nNext);
                SetFlag<HardEvent::MTE2_V>(
                    nxt == 0 ? kEvMte2V0 : kEvMte2V1);
            }
            WaitFlag<HardEvent::MTE2_V>(
                cur == 0 ? kEvMte2V0 : kEvMte2V1);
            Compute(cur, nCur);
            SetFlag<HardEvent::V_MTE3>(kEvVtoMte3);
            WaitFlag<HardEvent::V_MTE3>(kEvVtoMte3);
            CopyOut(cur, t, nCur, sCur);
            SetFlag<HardEvent::MTE3_V>(cur == 0 ? kEvMte3V0 : kEvMte3V1);
            SetFlag<HardEvent::MTE3_MTE2>(
                cur == 0 ? kEvMte3Mte20 : kEvMte3Mte21);
            outBusy[cur] = true;
            inBusy[cur] = true;
            t = tNext;
            nCur = nNext;
            sCur = sNext;
        }
        for (uint32_t s = 0; s < 2; ++s) {
            if (outBusy[s]) {
                WaitFlag<HardEvent::MTE3_V>(
                    s == 0 ? kEvMte3V0 : kEvMte3V1);
            }
            if (inBusy[s]) {
                WaitFlag<HardEvent::MTE3_MTE2>(
                    s == 0 ? kEvMte3Mte20 : kEvMte3Mte21);
            }
        }
    }

private:
    __aicore__ inline void NextGroup(uint32_t t, uint32_t &n, int32_t &slot0)
    {
        if (useArith_) {
            uint32_t rem = rowEnd_ - t;
            n = rem < kMaxGroup ? rem : kMaxGroup;
            uint32_t colRem = static_cast<uint32_t>(rowWidth_) - curCol_;
            if (colRem < n) {
                n = colRem;
            }
            slot0 = static_cast<int32_t>(
                curRow_ * static_cast<uint32_t>(cacheLen_)
                + static_cast<uint32_t>(slotStart_) + curCol_);
            curCol_ += n;
            if (curCol_ == static_cast<uint32_t>(rowWidth_)) {
                curCol_ = 0;
                ++curRow_;
            }
            return;
        }
        slot0 = slotGlobal_.GetValue(t);
        n = 1;
        while (n < kMaxGroup && t + n < rowEnd_
               && slotGlobal_.GetValue(t + n)
                  == slot0 + static_cast<int32_t>(n)) {
            ++n;
        }
    }

    __aicore__ inline LocalTensor<T> InTensor(uint32_t slot)
    {
        LocalTensor<T> all = inBuf_.Get<T>();
        return all[slot * inBytes_ / sizeof(T)];
    }

    __aicore__ inline LocalTensor<T> OutTensor(uint32_t slot)
    {
        LocalTensor<T> all = outBuf_.Get<T>();
        return all[slot * outBytes_ / sizeof(T)];
    }

    __aicore__ inline void CopyIn(uint32_t slot, uint32_t t, uint32_t n)
    {
        LocalTensor<T> in = InTensor(slot);
        uint64_t tokBase = static_cast<uint64_t>(t) * qkvElems_;
        DataCopy(in, qkvGlobal_[tokBase], n * qkvElems_);
        DataCopy(in[groupQkvElems_], cosGlobal_[t * kHeadDim],
                 n * kHeadDim);
        DataCopy(in[groupQkvElems_ + groupCosElems_],
                 sinGlobal_[t * kHeadDim], n * kHeadDim);
    }

    __aicore__ inline void RopeToFp32(const LocalTensor<float> &y,
                                      const LocalTensor<float> &cosF,
                                      const LocalTensor<float> &sinF,
                                      const LocalTensor<float> &sinNegF,
                                      LocalTensor<float> &dst,
                                      uint32_t heads)
    {
        LocalTensor<float> t1 = t1Buf_.Get<float>();
        LocalTensor<float> t2 = t2Buf_.Get<float>();
        Mul(t1, y, cosF, kHeadDim, static_cast<uint8_t>(heads),
            BinaryRepeatParams(1, 1, 1, kBlocksPerRow, kBlocksPerRow, 0));
        Mul(t2, y[kHalf], sinNegF, kHalf, static_cast<uint8_t>(heads),
            BinaryRepeatParams(1, 1, 1, kBlocksPerRow, kBlocksPerRow, 0));
        Mul(t2[kHalf], y, sinF[kHalf], kHalf, static_cast<uint8_t>(heads),
            BinaryRepeatParams(1, 1, 1, kBlocksPerRow, kBlocksPerRow, 0));
        Add(dst, t1, t2, kHeadDim, static_cast<uint8_t>(heads),
            BinaryRepeatParams(1, 1, 1, kBlocksPerRow, kBlocksPerRow,
                               kBlocksPerRow));
    }

    __aicore__ inline void Compute(uint32_t slot, uint32_t n)
    {
        LocalTensor<T> in = InTensor(slot);
        LocalTensor<T> out = OutTensor(slot);
        LocalTensor<float> yAll = yAllBuf_.Get<float>();
        LocalTensor<float> cosFAll = cosBuf_.Get<float>();
        LocalTensor<float> sinFAll = sinBuf_.Get<float>();
        LocalTensor<float> sinNegFAll = sinNegBuf_.Get<float>();
        LocalTensor<float> cosQAll = cosQBuf_.Get<float>();
        LocalTensor<float> sinQAll = sinQBuf_.Get<float>();
        LocalTensor<float> sinNegQAll = sinNegQBuf_.Get<float>();
        Cast(yAll, in, RoundMode::CAST_NONE,
             static_cast<int32_t>(n * qkvElems_));
        Cast(cosFAll, in[groupQkvElems_], RoundMode::CAST_NONE,
             n * kHeadDim);
        Cast(sinFAll, in[groupQkvElems_ + groupCosElems_],
             RoundMode::CAST_NONE, n * kHeadDim);
        Muls(sinNegFAll, sinFAll, -1.0f,
             static_cast<int32_t>(n * kHeadDim));
        if (qScale_ != 1.0f) {
            Muls(cosQAll, cosFAll, qScale_,
                 static_cast<int32_t>(n * kHeadDim));
            Muls(sinQAll, sinFAll, qScale_,
                 static_cast<int32_t>(n * kHeadDim));
            Muls(sinNegQAll, sinNegFAll, qScale_,
                 static_cast<int32_t>(n * kHeadDim));
        }
        LocalTensor<float> qFloatAll = qFloatBuf_.Get<float>();
        LocalTensor<float> kFloatAll = kFloatBuf_.Get<float>();
        for (uint32_t i = 0; i < n; ++i) {
            LocalTensor<float> y = yAll[i * qkvElems_];
            LocalTensor<float> cosF = cosFAll[i * kHeadDim];
            LocalTensor<float> sinF = sinFAll[i * kHeadDim];
            LocalTensor<float> sinNegF = sinNegFAll[i * kHeadDim];
            LocalTensor<float> cosQ = (qScale_ != 1.0f)
                ? cosQAll[i * kHeadDim] : cosF;
            LocalTensor<float> sinQ = (qScale_ != 1.0f)
                ? sinQAll[i * kHeadDim] : sinF;
            LocalTensor<float> sinNegQ = (qScale_ != 1.0f)
                ? sinNegQAll[i * kHeadDim] : sinNegF;
            LocalTensor<float> qf = qFloatAll[i * qElems_];
            LocalTensor<float> kf = kFloatAll[i * kvElems_];
            RopeToFp32(y, cosQ, sinQ, sinNegQ, qf, numQueryHeads_);
            RopeToFp32(y[qElems_], cosF, sinF, sinNegF, kf,
                       numKVHeads_);
        }
        Cast(out, qFloatAll, RoundMode::CAST_RINT,
             static_cast<int32_t>(n * qElems_));
        Cast(out[kMaxGroup * qElems_], kFloatAll, RoundMode::CAST_RINT,
             static_cast<int32_t>(n * kvElems_));
    }

    __aicore__ inline void CopyOut(uint32_t slot, uint32_t t, uint32_t n,
                                   int32_t slot0)
    {
        LocalTensor<T> in = InTensor(slot);
        LocalTensor<T> out = OutTensor(slot);
        DataCopy(qOutGlobal_[static_cast<uint64_t>(t) * qElems_], out,
                 n * qElems_);
        DataCopy(kCacheGlobal_[static_cast<uint64_t>(slot0) * kvElems_],
                 out[kMaxGroup * qElems_], n * kvElems_);
        {
            GlobalTensor<T> dst = vCacheGlobal_[
                static_cast<uint64_t>(slot0) * kvElems_];
            DataCopyParams params(
                static_cast<uint16_t>(n),
                static_cast<uint16_t>(kvElems_ * sizeof(T) / 32),
                static_cast<uint16_t>((qkvElems_ - kvElems_) * sizeof(T) / 32),
                0);
            DataCopy(dst, in[vOff_], params);
        }
    }

private:
    GlobalTensor<T> qkvGlobal_;
    GlobalTensor<T> cosGlobal_;
    GlobalTensor<T> sinGlobal_;
    GlobalTensor<int32_t> slotGlobal_;
    GlobalTensor<T> qOutGlobal_;
    GlobalTensor<T> kCacheGlobal_;
    GlobalTensor<T> vCacheGlobal_;

    TPipe pipe_;
    TBuf<TPosition::VECCALC> inBuf_;
    TBuf<TPosition::VECCALC> outBuf_;
    TBuf<TPosition::VECCALC> yBuf_;
    TBuf<TPosition::VECCALC> yAllBuf_;
    TBuf<TPosition::VECCALC> qFloatBuf_;
    TBuf<TPosition::VECCALC> kFloatBuf_;
    TBuf<TPosition::VECCALC> t1Buf_;
    TBuf<TPosition::VECCALC> t2Buf_;
    TBuf<TPosition::VECCALC> cosBuf_;
    TBuf<TPosition::VECCALC> sinBuf_;
    TBuf<TPosition::VECCALC> sinNegBuf_;
    TBuf<TPosition::VECCALC> cosQBuf_;
    TBuf<TPosition::VECCALC> sinQBuf_;
    TBuf<TPosition::VECCALC> sinNegQBuf_;

    uint32_t numTokens_;
    uint32_t numQueryHeads_;
    uint32_t numKVHeads_;
    uint32_t totalHeads_;
    uint32_t qkvElems_;
    uint32_t qElems_;
    uint32_t kvElems_;
    uint32_t qkHeads_;
    uint32_t vOff_;
    uint32_t groupQkvElems_;
    uint32_t groupCosElems_;
    uint32_t inBytes_;
    uint32_t outBytes_;
    float qScale_ = 1.0f;
    uint32_t blockIdx_;
    uint32_t blockNum_;
    uint32_t perCore_;
    uint32_t rowStart_;
    uint32_t rowEnd_;
    int64_t slotStart_;
    int64_t rowWidth_;
    int64_t cacheLen_;
    bool useArith_;
    uint32_t curRow_;
    uint32_t curCol_;
};

extern "C" __global__ __aicore__ void fused_qkv_rope_cache(
    GM_ADDR qkv, GM_ADDR cos, GM_ADDR sin, GM_ADDR slot, GM_ADDR qOut,
    GM_ADDR kCache, GM_ADDR vCache, int64_t numTokens,
    int64_t numQueryHeads, int64_t numKVHeads, int64_t headDim,
    int64_t dtypeCode, int64_t slotStart, int64_t rowWidth,
    int64_t cacheLen, float qScale)
{
    if (dtypeCode == 0) {
        if (headDim == 64) {
            FusedQkvRopeCache<half, 64> op;
            op.Init(qkv, cos, sin, slot, qOut, kCache, vCache,
                    static_cast<uint32_t>(numTokens),
                    static_cast<uint32_t>(numQueryHeads),
                    static_cast<uint32_t>(numKVHeads),
                    slotStart, rowWidth, cacheLen, qScale);
            op.Process();
        } else {
            FusedQkvRopeCache<half, 128> op;
            op.Init(qkv, cos, sin, slot, qOut, kCache, vCache,
                    static_cast<uint32_t>(numTokens),
                    static_cast<uint32_t>(numQueryHeads),
                    static_cast<uint32_t>(numKVHeads),
                    slotStart, rowWidth, cacheLen, qScale);
            op.Process();
        }
    } else {
        if (headDim == 64) {
            FusedQkvRopeCache<bfloat16_t, 64> op;
            op.Init(qkv, cos, sin, slot, qOut, kCache, vCache,
                    static_cast<uint32_t>(numTokens),
                    static_cast<uint32_t>(numQueryHeads),
                    static_cast<uint32_t>(numKVHeads),
                    slotStart, rowWidth, cacheLen, qScale);
            op.Process();
        } else {
            FusedQkvRopeCache<bfloat16_t, 128> op;
            op.Init(qkv, cos, sin, slot, qOut, kCache, vCache,
                    static_cast<uint32_t>(numTokens),
                    static_cast<uint32_t>(numQueryHeads),
                    static_cast<uint32_t>(numKVHeads),
                    slotStart, rowWidth, cacheLen, qScale);
            op.Process();
        }
    }
}
