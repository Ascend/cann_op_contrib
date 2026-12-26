/*
 * CPU-debug host test for the FusedQkRopeCache Ascend C kernel.
 *
 * Compiles the actual kernel (op_kernel/fused_qk_rope_cache.cpp) in
 * ASCENDC_CPU_DEBUG mode via the tikicpulib runtime and runs it on the host
 * CPU, comparing it against the decomposed reference pipeline:
 *
 *   x = split(qkv)                      [T, heads, D]
 *   y = RMSNorm(x, gamma, eps)          per head, fp32 math
 *   q, k = RoPE(y)                      rotate-half, cos/sin per token
 *   write q -> qOut, k -> kCache[slot], v -> vCache[slot]
 *
 * The kernel is specialized to head_dim == 128. Blocks are capped at 40
 * (historical bug: passing blockdim = T > 40 aborts inside
 * CheckNumBlocksForFfts).
 */
#include "tikicpulib.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" void fused_qk_rope_cache(uint8_t *qkv, uint8_t *qGamma, uint8_t *kGamma,
                                    uint8_t *cos, uint8_t *sin, uint8_t *slot,
                                    uint8_t *qOut, uint8_t *kCache, uint8_t *vCache,
                                    int64_t numTokens, int64_t numQueryHeads,
                                    int64_t numKVHeads, float eps, int64_t dtypeCode);

#ifndef QTYPE
#define QTYPE half
#endif

static inline float h2f(QTYPE h) { return static_cast<float>(h); }
static inline QTYPE f2h(float f) { return QTYPE(f); }

static void rope_ref(const std::vector<float> &x, const std::vector<float> &cos,
                     const std::vector<float> &sin, uint32_t r,
                     std::vector<float> &out)
{
    uint32_t h = r / 2;
    out = x;
    for (uint32_t i = 0; i < h; ++i) out[i] = x[i] * cos[i] - x[h + i] * sin[i];
    for (uint32_t i = h; i < r; ++i) out[i] = x[i] * cos[i] + x[i - h] * sin[i];
}

// per-head RMSNorm over the last dim (fp32 math, matching the kernel).
static void rmsnorm_ref(const std::vector<float> &x, const std::vector<float> &gamma,
                        uint32_t heads, uint32_t d, float eps,
                        std::vector<float> &out)
{
    out.resize(static_cast<size_t>(heads) * d);
    for (uint32_t h = 0; h < heads; ++h) {
        float sum = 0.0f;
        for (uint32_t i = 0; i < d; ++i) {
            float v = x[static_cast<size_t>(h) * d + i];
            sum += v * v;
        }
        float rstd = 1.0f / std::sqrt(sum / static_cast<float>(d) + eps);
        for (uint32_t i = 0; i < d; ++i) {
            out[static_cast<size_t>(h) * d + i] =
                x[static_cast<size_t>(h) * d + i] * rstd * gamma[i];
        }
    }
}

struct Config {
    uint32_t B, maxLen, Hq, Hk, D;
    int seed;
};

static void check_close(float got, float exp, const char *what, int index,
                        float tol, int &fails)
{
    if (std::fabs(got - exp) > tol) {
        if (fails < 20)
            printf("    MISMATCH %s[%d]: got=%f exp=%f\n", what, index, got, exp);
        ++fails;
    }
}

static int run_case(const Config &c, float tol)
{
    srand(c.seed);

    const uint32_t D = c.D;
    std::vector<uint32_t> len(c.B);
    uint32_t T = 0;
    for (uint32_t b = 0; b < c.B; ++b) {
        len[b] = 1 + rand() % c.maxLen;
        T += len[b];
    }

    // physical slots are allocated contiguously in sequence order.
    std::vector<int32_t> slotMapping(T);
    uint32_t physSlot = 0;
    {
        uint32_t t = 0;
        for (uint32_t b = 0; b < c.B; ++b) {
            for (uint32_t p = 0; p < len[b]; ++p) slotMapping[t++] = static_cast<int32_t>(physSlot++);
        }
    }
    const uint32_t numSlots = physSlot;
    const float eps = 1e-6f;

    const uint64_t totalHeads = static_cast<uint64_t>(c.Hq) + 2 * c.Hk;
    const uint64_t qkvElems = static_cast<uint64_t>(T) * totalHeads * D;
    const uint64_t qElems = static_cast<uint64_t>(T) * c.Hq * D;
    const uint64_t kvElems = static_cast<uint64_t>(numSlots) * c.Hk * D;

    std::vector<float> qkvF(qkvElems), cosF(static_cast<uint64_t>(T) * D),
        sinF(static_cast<uint64_t>(T) * D);
    std::vector<float> gq(D), gk(D);
    for (auto &v : qkvF) v = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
    for (auto &v : cosF) v = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
    for (auto &v : sinF) v = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
    for (auto &v : gq) v = static_cast<float>(rand()) / RAND_MAX + 0.5f;
    for (auto &v : gk) v = static_cast<float>(rand()) / RAND_MAX + 0.5f;

    uint8_t *qkv = static_cast<uint8_t *>(AscendC::GmAlloc(qkvElems * sizeof(QTYPE)));
    uint8_t *gqD = static_cast<uint8_t *>(AscendC::GmAlloc(D * sizeof(QTYPE)));
    uint8_t *gkD = static_cast<uint8_t *>(AscendC::GmAlloc(D * sizeof(QTYPE)));
    uint8_t *cc = static_cast<uint8_t *>(AscendC::GmAlloc(static_cast<uint64_t>(T) * D * sizeof(QTYPE)));
    uint8_t *ss = static_cast<uint8_t *>(AscendC::GmAlloc(static_cast<uint64_t>(T) * D * sizeof(QTYPE)));
    uint8_t *kCache = static_cast<uint8_t *>(AscendC::GmAlloc(kvElems * sizeof(QTYPE)));
    uint8_t *vCache = static_cast<uint8_t *>(AscendC::GmAlloc(kvElems * sizeof(QTYPE)));
    uint8_t *slot = static_cast<uint8_t *>(AscendC::GmAlloc(T * sizeof(int32_t)));
    uint8_t *qOut = static_cast<uint8_t *>(AscendC::GmAlloc(qElems * sizeof(QTYPE)));
    uint8_t *ws = static_cast<uint8_t *>(AscendC::GmAlloc(1024));

    QTYPE *qkvH = reinterpret_cast<QTYPE *>(qkv);
    QTYPE *gqH = reinterpret_cast<QTYPE *>(gqD);
    QTYPE *gkH = reinterpret_cast<QTYPE *>(gkD);
    QTYPE *cH = reinterpret_cast<QTYPE *>(cc);
    QTYPE *sH = reinterpret_cast<QTYPE *>(ss);
    QTYPE *kH = reinterpret_cast<QTYPE *>(kCache);
    QTYPE *vH = reinterpret_cast<QTYPE *>(vCache);
    int32_t *slotI = reinterpret_cast<int32_t *>(slot);

    for (uint64_t i = 0; i < qkvElems; ++i) qkvH[i] = f2h(qkvF[i]);
    for (uint32_t i = 0; i < D; ++i) { gqH[i] = f2h(gq[i]); gkH[i] = f2h(gk[i]); }
    for (uint64_t i = 0; i < static_cast<uint64_t>(T) * D; ++i) {
        cH[i] = f2h(cosF[i]);
        sH[i] = f2h(sinF[i]);
    }
    for (uint64_t i = 0; i < kvElems; ++i) { kH[i] = f2h(-0.5f); vH[i] = f2h(-0.5f); }
    for (uint32_t t = 0; t < T; ++t) slotI[t] = slotMapping[t];

    // historical bug: blockdim must stay within the core budget (40).
    const uint32_t coreNum = T < 24u ? T : 24u;
#ifdef DTYPE_BF16
    const int64_t dtype = 1;
#else
    const int64_t dtype = 0;
#endif
    ICPU_RUN_KF(fused_qk_rope_cache, coreNum, qkv, gqD, gkD, cc, ss, slot, qOut,
                kCache, vCache, static_cast<int64_t>(T),
                static_cast<int64_t>(c.Hq), static_cast<int64_t>(c.Hk), eps, dtype);

    int fails = 0;
    QTYPE *qOutH = reinterpret_cast<QTYPE *>(qOut);

    std::vector<float> row(D), rowNorm, rowRope, cosT(D), sinT(D), gqF(D), gkF(D);
    for (uint32_t i = 0; i < D; ++i) { gqF[i] = h2f(gqH[i]); gkF[i] = h2f(gkH[i]); }

    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t d = 0; d < D; ++d) { cosT[d] = h2f(cH[t * D + d]); sinT[d] = h2f(sH[t * D + d]); }
        uint64_t base = static_cast<uint64_t>(t) * totalHeads * D;
        // Q: norm -> rope -> qOut
        for (uint32_t hq = 0; hq < c.Hq; ++hq) {
            for (uint32_t d = 0; d < D; ++d) row[d] = h2f(qkvH[base + hq * D + d]);
            rmsnorm_ref(row, gqF, 1, D, eps, rowNorm);
            rope_ref(rowNorm, cosT, sinT, D, rowRope);
            for (uint32_t d = 0; d < D; ++d)
                check_close(h2f(qOutH[static_cast<uint64_t>(t) * c.Hq * D + hq * D + d]),
                            rowRope[d], "qOut", static_cast<int>((t * c.Hq + hq) * D + d), tol, fails);
        }
        // K: norm -> rope -> cache
        for (uint32_t hk = 0; hk < c.Hk; ++hk) {
            for (uint32_t d = 0; d < D; ++d)
                row[d] = h2f(qkvH[base + (c.Hq + hk) * D + d]);
            rmsnorm_ref(row, gkF, 1, D, eps, rowNorm);
            rope_ref(rowNorm, cosT, sinT, D, rowRope);
            uint32_t slotIdx = static_cast<uint32_t>(slotMapping[t]);
            for (uint32_t d = 0; d < D; ++d)
                check_close(h2f(kH[static_cast<uint64_t>(slotIdx) * c.Hk * D + hk * D + d]),
                            rowRope[d], "cacheK", static_cast<int>((t * c.Hk + hk) * D + d), tol, fails);
        }
        // V: pass-through -> cache
        for (uint32_t hv = 0; hv < c.Hk; ++hv) {
            uint32_t slotIdx = static_cast<uint32_t>(slotMapping[t]);
            for (uint32_t d = 0; d < D; ++d) {
                float expect = h2f(qkvH[base + (c.Hq + c.Hk + hv) * D + d]);
                check_close(h2f(vH[static_cast<uint64_t>(slotIdx) * c.Hk * D + hv * D + d]),
                            expect, "cacheV", static_cast<int>((t * c.Hk + hv) * D + d), tol, fails);
            }
        }
    }

    if (fails == 0) {
        printf("  [OK]  B=%u T=%u Hq=%u Hk=%u D=%u slots=%u\n",
               c.B, T, c.Hq, c.Hk, c.D, numSlots);
    } else {
        printf("  [FAIL] %d mismatches  B=%u T=%u Hq=%u Hk=%u D=%u\n",
               fails, c.B, T, c.Hq, c.Hk, c.D);
    }

    AscendC::GmFree(qkv);
    AscendC::GmFree(gqD);
    AscendC::GmFree(gkD);
    AscendC::GmFree(cc);
    AscendC::GmFree(ss);
    AscendC::GmFree(kCache);
    AscendC::GmFree(vCache);
    AscendC::GmFree(slot);
    AscendC::GmFree(qOut);
    AscendC::GmFree(ws);
    return fails;
}

int main()
{
    std::vector<Config> cases = {
        {1, 8, 16, 8, 128, 11},
        {3, 12, 16, 8, 128, 22},
        {2, 20, 8, 2, 128, 33},
        {2, 15, 8, 4, 128, 44},
        {4, 24, 16, 8, 128, 55},
        {1, 40, 16, 8, 128, 66},
    };
#ifdef DTYPE_BF16
    const float tol = 0.2f;  // bf16 has 8 explicit mantissa bits
#else
    const float tol = 0.05f;
#endif
    int total = 0;
    for (const auto &c : cases) total += run_case(c, tol);

    if (total == 0) {
        printf("\n[SUCCESS] FusedQkRopeCache CPU test passed (%zu configs).\n",
               cases.size());
    } else {
        printf("\n[FAILED] %d total mismatched elements.\n", total);
    }
    return total == 0 ? 0 : 1;
}
