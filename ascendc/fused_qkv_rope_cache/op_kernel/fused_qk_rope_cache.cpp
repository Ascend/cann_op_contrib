/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * FusedQkRopeCache Ascend C kernel: fused attention prologue for qwen3 S3
 * replay (direct kernel launch, no tiling data).
 *
 * One kernel replaces the per-layer device sequence
 *     q/k/v GEMM split -> q_norm RMSNorm -> k_norm RMSNorm -> RoPE
 *     -> scatter K/V into the static BSND KV cache
 * with:
 *   1. split a packed QKV tensor [T, Hq + 2*Hk, D] along the head axis,
 *   2. per-head RMSNorm on Q and K (gamma from q_norm / k_norm),
 *   3. rotate-half RoPE on Q and K (full rotary, cos/sin per token),
 *   4. write Q as [T, Hq, D] and scatter K/V into slot-indexed BSND caches
 *      kCache/vCache = [numSlots, Hk, D] (slot = b * cacheLen + pos).
 *
 * All arithmetic is fp32 (the reference model computes RMSNorm/RoPE in fp32
 * before casting back); inputs/outputs are fp16 or bf16. Splitting D into
 * two halves lets every RoPE / gamma multiply use the "repeat stride 0"
 * broadcast of the vector unit, so no per-head gamma/cos/sin expansion is
 * needed. Per-head RMSNorm scale is applied with one Muls per head.
 *
 * The kernel is D == 128 specialized (qwen3-0.6b full attention); the host
 * wrapper rejects other geometries and the Python side falls back to the
 * decomposed ops.
 *
 * Parallelization is "scatter by token": core c processes flat tokens
 * c, c + blockDim, c + 2*blockDim, ... Input/output UB buffers are double
 * buffered so the token's HBM copy overlaps the previous token's vector
 * work.
 */
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kHalf = kHeadDim / 2;                        // 64
constexpr uint32_t kBlocksPerRow = kHeadDim * sizeof(float) / 32;  // 16
constexpr uint32_t kHalfBlocks = kHalf * sizeof(float) / 32;       // 8

// Event ids (V220 has 8). The V pass-through is stored straight from the
// input buffer, so both consumers of a buffer slot need their own event:
//   - the vector unit (out buffer) waits MTE3->V before overwriting it,
//   - the MTE2 prefetch (in buffer) waits MTE3->MTE2 before overwriting it.
// (Waiting MTE3->V only stalls the vector pipe; it does not order the
// scalar-issued MTE2 prefetch, which used to corrupt V for long batches.)
constexpr int32_t kEvMte2V0 = 0;
constexpr int32_t kEvMte2V1 = 1;
constexpr int32_t kEvVtoMte3 = 2;   // set+wait adjacent, shared by both slots
constexpr int32_t kEvMte3V0 = 3;
constexpr int32_t kEvMte3V1 = 4;
constexpr int32_t kEvMte3Mte20 = 5;
constexpr int32_t kEvMte3Mte21 = 6;
constexpr int32_t kEvVtoS = 7;
}  // namespace

template <typename T>
class FusedQkRopeCache {
public:
    __aicore__ inline FusedQkRopeCache() {}

    __aicore__ inline void Init(GM_ADDR qkvGm, GM_ADDR qGammaGm, GM_ADDR kGammaGm,
                                GM_ADDR cosGm, GM_ADDR sinGm, GM_ADDR slotGm,
                                GM_ADDR qOutGm, GM_ADDR kCacheGm, GM_ADDR vCacheGm,
                                uint32_t numTokens, uint32_t numQueryHeads,
                                uint32_t numKVHeads, float eps)
    {
        numTokens_ = numTokens;
        numQueryHeads_ = numQueryHeads;
        numKVHeads_ = numKVHeads;
        totalHeads_ = numQueryHeads_ + 2 * numKVHeads_;
        eps_ = eps;
        qkvElems_ = totalHeads_ * kHeadDim;
        qElems_ = numQueryHeads_ * kHeadDim;
        kvElems_ = numKVHeads_ * kHeadDim;
        maxHeads_ = numQueryHeads_ > numKVHeads_ ? numQueryHeads_ : numKVHeads_;

        qkvGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(qkvGm));
        qGammaGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(qGammaGm));
        kGammaGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(kGammaGm));
        cosGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(cosGm));
        sinGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(sinGm));
        slotGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(slotGm));
        qOutGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(qOutGm));
        kCacheGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(kCacheGm));
        vCacheGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(vCacheGm));

        // in buffer: qkv row | cos | sin (T)
        inBytes_ = (qkvElems_ + 2 * kHeadDim) * sizeof(T);
        outBytes_ = (qElems_ + 2 * kvElems_) * sizeof(T);
        pipe_.InitBuffer(inBuf_, 2 * inBytes_);
        pipe_.InitBuffer(outBuf_, 2 * outBytes_);
        pipe_.InitBuffer(yBuf_, maxHeads_ * kHeadDim * sizeof(float));
        pipe_.InitBuffer(t1Buf_, maxHeads_ * kHeadDim * sizeof(float));
        pipe_.InitBuffer(t2Buf_, maxHeads_ * kHeadDim * sizeof(float));
        pipe_.InitBuffer(sumWorkBuf_,
                         (maxHeads_ * kBlocksPerRow > kHeadDim
                              ? maxHeads_ * kBlocksPerRow
                              : kHeadDim) * sizeof(float));
        pipe_.InitBuffer(gammaQBuf_, kHeadDim * sizeof(float));
        pipe_.InitBuffer(gammaKBuf_, kHeadDim * sizeof(float));
        pipe_.InitBuffer(cosBuf_, kHeadDim * sizeof(float));
        pipe_.InitBuffer(sinBuf_, kHeadDim * sizeof(float));

        blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
        blockNum_ = static_cast<uint32_t>(GetBlockNum());
        if (blockNum_ == 0) {
            blockNum_ = 1;
        }
    }

    __aicore__ inline void Process()
    {
        // gamma is shared by all tokens: stage it once per core through the
        // input scratch buffer and keep the fp32 copy resident.
        LocalTensor<T> gammaQ = inBuf_.Get<T>();
        LocalTensor<T> gammaK = gammaQ[kHeadDim];
        DataCopy(gammaQ, qGammaGlobal_, kHeadDim);
        DataCopy(gammaK, kGammaGlobal_, kHeadDim);
        SetFlag<HardEvent::MTE2_V>(kEvMte2V0);
        WaitFlag<HardEvent::MTE2_V>(kEvMte2V0);
        LocalTensor<float> gammaQF = gammaQBuf_.Get<float>();
        LocalTensor<float> gammaKF = gammaKBuf_.Get<float>();
        Cast(gammaQF, gammaQ, RoundMode::CAST_NONE, kHeadDim);
        Cast(gammaKF, gammaK, RoundMode::CAST_NONE, kHeadDim);
        // the fp32 gamma must be consumed before the staging area is reused
        // for the first token (vector read -> MTE2 write ordering).
        SetFlag<HardEvent::V_MTE2>(kEvVtoMte3);
        WaitFlag<HardEvent::V_MTE2>(kEvVtoMte3);

        uint32_t tokens = 0;
        for (uint32_t t = blockIdx_; t < numTokens_; t += blockNum_) {
            ++tokens;
        }
        if (tokens == 0) {
            return;
        }

        CopyIn(0, blockIdx_);
        SetFlag<HardEvent::MTE2_V>(kEvMte2V0);
        bool outBusy[2] = {false, false};
        bool inBusy[2] = {false, false};
        for (uint32_t i = 0; i < tokens; ++i) {
            uint32_t cur = i & 1U;
            uint32_t nxt = 1U - cur;
            uint32_t t = blockIdx_ + i * blockNum_;
            // The V pass-through is stored straight from the input buffer, so
            // the previous store must drain before either buffer is reused:
            // MTE3->MTE2 for the input prefetch, MTE3->V for the output
            // vector writes.
            if (inBusy[nxt]) {
                WaitFlag<HardEvent::MTE3_MTE2>(nxt == 0 ? kEvMte3Mte20 : kEvMte3Mte21);
                inBusy[nxt] = false;
            }
            if (outBusy[nxt]) {
                WaitFlag<HardEvent::MTE3_V>(nxt == 0 ? kEvMte3V0 : kEvMte3V1);
                outBusy[nxt] = false;
            }
            if (i + 1 < tokens) {
                CopyIn(nxt, t + blockNum_);
                SetFlag<HardEvent::MTE2_V>(nxt == 0 ? kEvMte2V0 : kEvMte2V1);
            }
            WaitFlag<HardEvent::MTE2_V>(cur == 0 ? kEvMte2V0 : kEvMte2V1);
            Compute(cur);
            SetFlag<HardEvent::V_MTE3>(kEvVtoMte3);
            WaitFlag<HardEvent::V_MTE3>(kEvVtoMte3);
            CopyOut(cur, t, slots_[cur]);
            SetFlag<HardEvent::MTE3_V>(cur == 0 ? kEvMte3V0 : kEvMte3V1);
            SetFlag<HardEvent::MTE3_MTE2>(cur == 0 ? kEvMte3Mte20 : kEvMte3Mte21);
            outBusy[cur] = true;
            inBusy[cur] = true;
        }
        // drain the residual MTE3 flags so the CPU-debug sync checker sees
        // every set flag paired with a wait.
        for (uint32_t s = 0; s < 2; ++s) {
            if (outBusy[s]) {
                WaitFlag<HardEvent::MTE3_V>(s == 0 ? kEvMte3V0 : kEvMte3V1);
            }
            if (inBusy[s]) {
                WaitFlag<HardEvent::MTE3_MTE2>(s == 0 ? kEvMte3Mte20 : kEvMte3Mte21);
            }
        }
    }

private:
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

    __aicore__ inline void CopyIn(uint32_t slot, uint32_t t)
    {
        LocalTensor<T> in = InTensor(slot);
        uint64_t tokenBase = static_cast<uint64_t>(t) * qkvElems_;
        DataCopy(in, qkvGlobal_[tokenBase], qkvElems_);
        DataCopy(in[qkvElems_], cosGlobal_[static_cast<uint64_t>(t) * kHeadDim], kHeadDim);
        DataCopy(in[qkvElems_ + kHeadDim],
                 sinGlobal_[static_cast<uint64_t>(t) * kHeadDim], kHeadDim);
        // slot is int32 and this core owns it for the whole pipeline stage;
        // reading it now hides the scalar GM latency behind the copies.
        slots_[slot] = slotGlobal_.GetValue(t);
    }

    __aicore__ inline void Compute(uint32_t slot)
    {
        LocalTensor<T> in = InTensor(slot);
        LocalTensor<T> out = OutTensor(slot);
        LocalTensor<float> cosF = cosBuf_.Get<float>();
        LocalTensor<float> sinF = sinBuf_.Get<float>();
        Cast(cosF, in[qkvElems_], RoundMode::CAST_NONE, kHeadDim);
        Cast(sinF, in[qkvElems_ + kHeadDim], RoundMode::CAST_NONE, kHeadDim);
        NormRope(in, gammaQBuf_.Get<float>(), numQueryHeads_, out);
        NormRope(in[qElems_], gammaKBuf_.Get<float>(), numKVHeads_,
                 out[qElems_]);
    }

    // src = [heads, D] T block; dst = [heads, D] T block (norm + rope applied).
    __aicore__ inline void NormRope(const LocalTensor<T> &src,
                                    const LocalTensor<float> &gamma,
                                    uint32_t heads, LocalTensor<T> dst)
    {
        LocalTensor<float> y = yBuf_.Get<float>();
        LocalTensor<float> t1 = t1Buf_.Get<float>();
        LocalTensor<float> t2 = t2Buf_.Get<float>();
        LocalTensor<float> cosF = cosBuf_.Get<float>();
        LocalTensor<float> sinF = sinBuf_.Get<float>();
        uint32_t num = heads * kHeadDim;

        Cast(y, src, RoundMode::CAST_NONE, num);
        Mul(t1, y, y, num);
        // Batched per-head reduction on device (replaces one level-2
        // ReduceSum per head): BlockReduceSum folds each 32B block (8 fp32) of
        // a 64-element repeat, giving 16 partials per head; one
        // WholeReduceSum call then folds 8 heads' partials (the dav-c220
        // instruction processes at most 8 repeats per call, and its
        // dstRepStride is in elements). Head sums land at h * 8 floats
        // (32B aligned).
        LocalTensor<float> rtmp = sumWorkBuf_.Get<float>();
#ifdef ASCENDC_CPU_DEBUG
        // CPU simulator: WholeReduceSum dst stride follows the 32B-block
        // convention, so validate the math with the level-2 reduce instead.
        for (uint32_t h = 0; h < heads; ++h) {
            ReduceSum(t2[h * kHalfBlocks], t1[h * kHeadDim], rtmp,
                      static_cast<int32_t>(kHeadDim));
        }
#else
        BlockReduceSum(rtmp, t1, static_cast<int32_t>(2 * heads), 64,
                       1, 1, kHalfBlocks);
        uint64_t mask16[2] = {0xFFFFULL, 0ULL};
        for (uint32_t h0 = 0; h0 < heads; h0 += 8) {
            uint32_t n = (heads - h0) < 8 ? (heads - h0) : 8;
            WholeReduceSum(t2[h0 * kHalfBlocks], rtmp[h0 * kBlocksPerRow],
                           mask16, static_cast<int32_t>(n), kHalfBlocks, 1,
                           2);
        }
#endif
        // 1/kHeadDim as a literal: CANN 9.2.1 aicore rejects float<-uint casts.
        Muls(t2, t2, kHeadDim == 128 ? 0.0078125f : 1.0f,
             static_cast<int32_t>(heads * kHalfBlocks));
        Adds(t2, t2, eps_, static_cast<int32_t>(heads * kHalfBlocks));
        // dav-c220 Rsqrt is an approximate instruction (~2e-3 relative
        // error). qwen3 q/k_norm gammas reach ~100, so that error is visible
        // in fp16 and diverges the S3 verify; one Newton-Raphson step brings
        // it back to ~1e-5. t1 (squared input, already consumed) becomes the
        // rstd output, sumWorkBuf_ is the scratch.
        Rsqrt(t1, t2, static_cast<int32_t>(heads * kHalfBlocks));
        Mul(rtmp, t1, t1, static_cast<int32_t>(heads * kHalfBlocks));
        Mul(rtmp, rtmp, t2, static_cast<int32_t>(heads * kHalfBlocks));
        Muls(rtmp, rtmp, -0.5f, static_cast<int32_t>(heads * kHalfBlocks));
        Adds(rtmp, rtmp, 1.5f, static_cast<int32_t>(heads * kHalfBlocks));
        Mul(t1, t1, rtmp, static_cast<int32_t>(heads * kHalfBlocks));
        SetFlag<HardEvent::V_S>(kEvVtoS);
        WaitFlag<HardEvent::V_S>(kEvVtoS);
        for (uint32_t h = 0; h < heads; ++h) {
            float rstd = t1.GetValue(h * kHalfBlocks);
            Muls(y[h * kHeadDim], y[h * kHeadDim], rstd, kHalf, 2,
                 UnaryRepeatParams(1, 1, kHalfBlocks, kHalfBlocks));
        }
        // gamma: broadcast the first/second 64-d half of the weight to every
        // head with repeat stride 0.
        Mul(y, y, gamma, kHalf, static_cast<uint8_t>(heads),
            BinaryRepeatParams(1, 1, 1, kBlocksPerRow, kBlocksPerRow, 0));
        Mul(y[kHalf], y[kHalf], gamma[kHalf], kHalf,
            static_cast<uint8_t>(heads),
            BinaryRepeatParams(1, 1, 1, kBlocksPerRow, kBlocksPerRow, 0));
        // rotate-half RoPE: out1 = y1*cos1 - y2*sin1,
        //                   out2 = y2*cos2 + y1*sin2.
        Mul(t1, y, cosF, kHalf, static_cast<uint8_t>(heads),
            BinaryRepeatParams(1, 1, 1, kBlocksPerRow, kBlocksPerRow, 0));
        Mul(t1[kHalf], y[kHalf], cosF[kHalf], kHalf,
            static_cast<uint8_t>(heads),
            BinaryRepeatParams(1, 1, 1, kBlocksPerRow, kBlocksPerRow, 0));
        Mul(t2, y[kHalf], sinF, kHalf, static_cast<uint8_t>(heads),
            BinaryRepeatParams(1, 1, 1, kBlocksPerRow, kBlocksPerRow, 0));
        Mul(t2[kHalf], y, sinF[kHalf], kHalf,
            static_cast<uint8_t>(heads),
            BinaryRepeatParams(1, 1, 1, kBlocksPerRow, kBlocksPerRow, 0));
        Sub(y, t1, t2, kHalf, static_cast<uint8_t>(heads),
            BinaryRepeatParams(1, 1, 1, kBlocksPerRow, kBlocksPerRow,
                               kBlocksPerRow));
        Add(y[kHalf], t1[kHalf], t2[kHalf], kHalf,
            static_cast<uint8_t>(heads),
            BinaryRepeatParams(1, 1, 1, kBlocksPerRow, kBlocksPerRow,
                               kBlocksPerRow));
        Cast(dst, y, RoundMode::CAST_RINT, num);
    }

    __aicore__ inline void CopyOut(uint32_t slot, uint32_t t, int32_t slotIdx)
    {
        LocalTensor<T> in = InTensor(slot);
        LocalTensor<T> out = OutTensor(slot);
        DataCopy(qOutGlobal_[static_cast<uint64_t>(t) * qElems_], out, qElems_);
        uint64_t cacheBase = static_cast<uint64_t>(slotIdx) * kvElems_;
        DataCopy(kCacheGlobal_[cacheBase], out[qElems_], kvElems_);
        // V is a pure pass-through: store it straight from the input buffer,
        // avoiding a UB-to-UB copy (no vector work for V).
        DataCopy(vCacheGlobal_[cacheBase],
                 in[static_cast<uint32_t>(numQueryHeads_ + numKVHeads_) * kHeadDim],
                 kvElems_);
    }

private:
    GlobalTensor<T> qkvGlobal_;
    GlobalTensor<T> qGammaGlobal_;
    GlobalTensor<T> kGammaGlobal_;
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
    TBuf<TPosition::VECCALC> t1Buf_;
    TBuf<TPosition::VECCALC> t2Buf_;
    TBuf<TPosition::VECCALC> sumWorkBuf_;
    TBuf<TPosition::VECCALC> gammaQBuf_;
    TBuf<TPosition::VECCALC> gammaKBuf_;
    TBuf<TPosition::VECCALC> cosBuf_;
    TBuf<TPosition::VECCALC> sinBuf_;

    uint32_t numTokens_;
    uint32_t numQueryHeads_;
    uint32_t numKVHeads_;
    uint32_t totalHeads_;
    uint32_t qkvElems_;
    uint32_t qElems_;
    uint32_t kvElems_;
    uint32_t maxHeads_;
    uint32_t inBytes_;
    uint32_t outBytes_;
    uint32_t blockIdx_;
    uint32_t blockNum_;
    float eps_;
    int32_t slots_[2];
};

extern "C" __global__ __aicore__ void fused_qk_rope_cache(
    GM_ADDR qkv, GM_ADDR qGamma, GM_ADDR kGamma, GM_ADDR cos, GM_ADDR sin,
    GM_ADDR slot, GM_ADDR qOut, GM_ADDR kCache, GM_ADDR vCache,
    int64_t numTokens, int64_t numQueryHeads, int64_t numKVHeads,
    float eps, int64_t dtypeCode)
{
    // dtypeCode: 0 = float16, 1 = bfloat16.
    if (dtypeCode == 0) {
        FusedQkRopeCache<half> op;
        op.Init(qkv, qGamma, kGamma, cos, sin, slot, qOut, kCache, vCache,
                static_cast<uint32_t>(numTokens),
                static_cast<uint32_t>(numQueryHeads),
                static_cast<uint32_t>(numKVHeads), eps);
        op.Process();
    } else {
        FusedQkRopeCache<bfloat16_t> op;
        op.Init(qkv, qGamma, kGamma, cos, sin, slot, qOut, kCache, vCache,
                static_cast<uint32_t>(numTokens),
                static_cast<uint32_t>(numQueryHeads),
                static_cast<uint32_t>(numKVHeads), eps);
        op.Process();
    }
}
