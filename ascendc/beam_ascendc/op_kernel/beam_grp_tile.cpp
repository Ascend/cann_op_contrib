// BeamGrpTile：每 decode 步构造组融合注意力的 packed 后缀槽位 tile [G][bls]。
//
// 语义与 Python 侧 _prep_beam_grp 的 torch 路径完全一致：
//   suf[j] = clamp(seq_lens[grp[g*bw+j]] - plen[g], 0, sm)（行缺失为 0）
//   packed 后缀按行序紧排在 [0, sufTot)，随后是组共享前缀 [sufTot, sufTot+plen)
//   后缀第 j 行第 t 列槽位 = req_to_token[rp(row_j) * stride + plen + t]
//   前缀第 p 列槽位       = req_to_token[rp(leader_row_g) * stride + p]
//   [sufTot+plen, bls) 为不被读取的填充列，写互不相同的合法小槽位。
// 把原 ~35 个小 torch 算子（host ~3ms/步）压成 1 次算子调用。
#include "kernel_operator.h"
#include "beam_grp_tile_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t kMaxBw = 8;
constexpr float kNegInf = -3.4e38f;

// 把 mask 行 [a, b) 列写为 val（与 GrpAttnPv 的 FillWindow 相同：32B 对齐起点 +
// 硬件 bitmask 只写窗口内 lane，窗口起止无需对齐）。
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

extern "C" __global__ __aicore__ void beam_grp_tile(GM_ADDR rtt, GM_ADDR rp, GM_ADDR lens,
                                                    GM_ADDR grp, GM_ADDR plen, GM_ADDR shape_ref,
                                                    GM_ADDR tile, GM_ADDR mask, GM_ADDR workspace,
                                                    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(BeamGrpTileTilingData);
    GET_TILING_DATA(tilingData, tiling);

    const int32_t n_groups = static_cast<int32_t>(tilingData.n_groups);
    const int32_t bw = static_cast<int32_t>(tilingData.bw);
    const int32_t bp = static_cast<int32_t>(tilingData.bp);
    const int32_t sm = static_cast<int32_t>(tilingData.sm);
    const int32_t bls = static_cast<int32_t>(tilingData.bls);
    const int32_t stride = static_cast<int32_t>(tilingData.stride);
    const int32_t blocks = static_cast<int32_t>(tilingData.blocks);
    const int32_t blk = static_cast<int32_t>(GetBlockIdx());
    const int32_t gq = (tilingData.gq == 0) ? 1 : static_cast<int32_t>(tilingData.gq);

    GlobalTensor<int32_t> rttGm;
    GlobalTensor<int64_t> rpGm;
    GlobalTensor<int64_t> lenGm;
    GlobalTensor<int32_t> grpGm;
    GlobalTensor<int32_t> plenGm;
    GlobalTensor<int32_t> tileGm;
    GlobalTensor<float> maskGm;
    rttGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(rtt));
    rpGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(rp));
    lenGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(lens));
    grpGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(grp));
    plenGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(plen));
    tileGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(tile));
    maskGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(mask));
    (void)shape_ref;
    (void)workspace;

    TPipe pipe;
    TBuf<TPosition::VECCALC> rowsBuf;
    TBuf<TPosition::VECCALC> tileBuf;
    TBuf<TPosition::VECCALC> maskBuf;
    const int32_t rowLen = bp + sm;   // 每行读取列数（prefix + 单行后缀）
    // req_to_token 行 stride 可能非 8 元素（32B）倍数（如 40964），行起点需向下
    // 对齐到 8 元素后再 DataCopy，UB 行步长留出最多 7 个元素的对齐前缀。
    const int32_t ubRow = (rowLen + 14) & ~7;
    const int32_t mrows = bw * gq * 2;   // 每 (beam,query) 2 个 q head 行
    if (g_coreType != AIC) {
        pipe.InitBuffer(rowsBuf, kMaxBw * ubRow * sizeof(int32_t));
        pipe.InitBuffer(tileBuf, bls * sizeof(int32_t));
        // 最大 gq=8 时 mask 行数 = kMaxBw*8*2；UB 预算 ~120KB < 192KB
        pipe.InitBuffer(maskBuf, kMaxBw * 8 * 2 * bls * sizeof(float));
    }

    for (int32_t g = blk; g < n_groups; g += blocks) {
        LocalTensor<int32_t> rows = rowsBuf.Get<int32_t>();
        LocalTensor<int32_t> out = tileBuf.Get<int32_t>();
        const int32_t plen = plenGm.GetValue(g);

        int32_t rowId[kMaxBw];
        int32_t suf[kMaxBw];
        int32_t s0[kMaxBw];
        int32_t sufTot = 0;
        for (int32_t j = 0; j < bw; ++j) {
            rowId[j] = grpGm.GetValue(g * bw + j);
            int32_t s = 0;
            if (rowId[j] >= 0) {
                const int64_t sl = lenGm.GetValue(
                    static_cast<int64_t>(rowId[j]) * gq + (gq - 1));
                const int64_t d = sl - static_cast<int64_t>(plen);
                if (d > 0) {
                    s = (d > sm) ? sm : static_cast<int32_t>(d);
                }
            }
            s0[j] = sufTot;
            suf[j] = s;
            sufTot += s;
        }

        // 搬入各有效行的 req_to_token 切片 [0, bp+sm)：GM 源地址按 8 元素(32B)
        // 向下对齐，长度补到 8 的倍数，UB 内按 rowPad 偏移取有效列。
        int32_t rowPad[kMaxBw];
        for (int32_t j = 0; j < bw; ++j) {
            rowPad[j] = 0;
            if (rowId[j] >= 0) {
                const int64_t rpj = rpGm.GetValue(rowId[j]);
                const int64_t off = rpj * static_cast<int64_t>(stride);
                const int64_t base = off & ~static_cast<int64_t>(7);
                const int32_t pad = static_cast<int32_t>(off - base);
                const int32_t alen = (rowLen + pad + 7) & ~7;
                rowPad[j] = pad;
                DataCopy(rows[j * ubRow], rttGm[base], alen);
            }
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        int32_t c = 0;
        for (int32_t j = 0; j < bw; ++j) {
            const int32_t baseOff = j * ubRow + rowPad[j] + plen;
            for (int32_t t = 0; t < suf[j]; ++t) {
                out.SetValue(c++, rows.GetValue(baseOff + t));
            }
        }
        const int32_t nPre = (plen < bp) ? plen : bp;
        if (nPre > 0 && rowId[0] >= 0) {
            const int32_t preBase = rowPad[0];
            for (int32_t p = 0; p < nPre; ++p) {
                out.SetValue(c++, rows.GetValue(preBase + p));
            }
        } else {
            for (int32_t p = 0; p < nPre; ++p) {
                out.SetValue(c++, p);
            }
        }
        // 未被读取的填充列：写行内互不相同的合法小槽位
        while (c < bls) {
            int32_t pcol = c - sufTot;
            if (pcol < 0) {
                pcol = 0;
            }
            if (pcol >= bp) {
                pcol = bp - 1;
            }
            out.SetValue(c++, pcol);
        }

        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopy(tileGm[static_cast<int64_t>(g) * bls], out, bls);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);

        // 组 mask 预构建（[gq][bw*2][bls] fp32）：前缀 [0,nPre) 与各 (beam,query)
        // 后缀窗口为 0，其余 -inf；缺失 beam 行保持全 -inf。
        LocalTensor<float> maskL = maskBuf.Get<float>();
        Duplicate(maskL, kNegInf, mrows * bls);
        for (int32_t j = 0; j < bw; ++j) {
            if (rowId[j] < 0) {
                continue;
            }
            for (int32_t jq = 0; jq < gq; ++jq) {
                const int64_t lv = lenGm.GetValue(
                    static_cast<int64_t>(rowId[j]) * gq + jq);
                int32_t sj = static_cast<int32_t>(lv - static_cast<int64_t>(plen));
                if (sj < 0) {
                    sj = 0;
                }
                if (sj > sm) {
                    sj = sm;
                }
                const int32_t m = (jq * bw + j) * 2;
                FillWindow(maskL[m * bls], sufTot, sufTot + nPre, 0.0f);
                FillWindow(maskL[m * bls], s0[j], s0[j] + sj, 0.0f);
                if (m + 1 < mrows) {
                    Adds(maskL[(m + 1) * bls], maskL[m * bls], 0.0f, bls);
                }
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(maskGm[static_cast<int64_t>(g) * mrows * bls], maskL, mrows * bls);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
}
