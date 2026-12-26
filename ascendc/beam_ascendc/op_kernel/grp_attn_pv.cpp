// GrpAttnPv：scale + 掩码 + SoftMax + P·V（与 GrpAttnQk、GrpAttnAsm 组成三算子链路）。
//
// packed 后缀布局（无 padding）：每行后缀长度 suf_j = lens[row]-plen（夹在 [0,kSM]），
// 按行序紧排在 [0, sufTot)，前缀紧随 [sufTot, sufTot+min(plen,bp))；nEnd = sufTot + nPre。
// 流水化要点：AIV 侧不再等待 cube（IterateAll<false> 异步下发），因此下一组的
// gather/softmax 与当前组的 P·V 重叠；为免覆盖还没被 cube 读走的 tile，每组
// 使用自己的 workspace 槽位（iters 个槽）。O 直接写输出张量，由 GrpAttnAsm 拼装。
#include "kernel_operator.h"
#include "grp_attn_pv_tiling.h"
#include "adv_api/matmul_intf.h"
#include "adv_api/matmul/matmul.h"
#include "adv_api/activation/softmax.h"

using namespace AscendC;

namespace {
constexpr int32_t kH = 16;       // q head 数
constexpr int32_t kKVH = 8;      // kv head 数
constexpr int32_t kD = 128;      // head_dim
constexpr int32_t kBW = 4;       // beam 宽
constexpr int32_t kHeads = 2;    // 每 kv head 的 q head 数
constexpr int32_t kMP = 16;      // M 补到 16（cube 最小 M）
constexpr int32_t kRows = 8;     // 有效行 = kBW * kHeads
constexpr int32_t kSM = 24;      // 后缀位块宽
constexpr int32_t kQkvW = kKVH * kD;   // 每 token 的 KV 元素数（1024）
constexpr int32_t kChunk = 20;   // V 搬运每块 token 数
constexpr float kNegInf = -3.4e38f;
constexpr int32_t kMaxG = 512;
constexpr int32_t kMaxRows = 2048;

// 把 mask 行 [a, b) 列写为 val（32B 对齐起点 + 硬件 bitmask 只写窗口内 lane，
// 窗口起止无需对齐）。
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

// cube 用 fp16：V staging 只需 int8→half 一次 cast；O 以 half 落地，Asm 转回 bf16。
using A_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, half, false, LayoutMode::NORMAL>;
using B_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, half, false, LayoutMode::BSNGD>;
using C_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, half, false, LayoutMode::NORMAL>;
using BIAS_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, float, false, LayoutMode::NORMAL>;
__aicore__ constexpr MatmulConfig MakePvBatchCfg()
{
    MatmulConfig c = CFG_NORM;
    c.isBiasBatch = false;
    return c;
}
constexpr MatmulConfig kPvBatchCfg = MakePvBatchCfg();

extern "C" __global__ __aicore__ void grp_attn_pv(GM_ADDR s, GM_ADDR v, GM_ADDR slots,
                                                  GM_ADDR plens, GM_ADDR lens, GM_ADDR grp,
                                                  GM_ADDR v_scale, GM_ADDR mask, GM_ADDR o,
                                                  GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    REGISTER_TILING_DEFAULT(GrpAttnPvTilingData);
    GET_TILING_DATA(tilingData, tiling);

    const int32_t groups = static_cast<int32_t>(tilingData.groups);
    const int32_t bls = static_cast<int32_t>(tilingData.bls);
    const int32_t gq = (tilingData.gq == 0) ? 1 : static_cast<int32_t>(tilingData.gq);
    const int32_t chunkQ = (tilingData.chunkQ == 0)
                               ? ((gq == 1) ? 1 : ((gq > 4) ? 4 : gq))
                               : static_cast<int32_t>(tilingData.chunkQ);
    const int32_t chunks = (tilingData.chunks == 0)
                               ? ((gq == 1) ? 1 : ((gq + chunkQ - 1) / chunkQ))
                               : static_cast<int32_t>(tilingData.chunks);
    const int32_t mChunk = (tilingData.mChunk == 0)
                               ? ((gq == 1) ? kMP : (chunkQ * kRows))
                               : static_cast<int32_t>(tilingData.mChunk);
    const int32_t chunkRows = (gq == 1) ? kRows : mChunk;
    const int32_t maskRowsPerGroup = (gq == 1) ? kRows : (gq * kRows);
    // 每 chunk 一份 P 缓冲（512B 对齐），AIV 写、cube 异步消费
    const int64_t pChunkBytes =
        ((static_cast<int64_t>(kKVH) * mChunk * bls * static_cast<int64_t>(sizeof(half)) + 511) /
         512) * 512;
    const int64_t pChunkElems = pChunkBytes / 2;
    // 前缀区宽度（列）：[0, bp) 是组共享前缀，[bp, bls) 是 BW 个后缀位块。
    const int32_t bp = bls - kBW * kSM;
    const int32_t blocks = static_cast<int32_t>(GetBlockNum());
    const int32_t blk = static_cast<int32_t>(GetBlockIdx());
    const uint32_t stage = tilingData.stage;
    const float scale = tilingData.scale;

    GlobalTensor<float> sGm;
    GlobalTensor<int8_t> vGm;
    GlobalTensor<int32_t> slotsGm;
    GlobalTensor<int32_t> plenGm;
    GlobalTensor<int32_t> lensGm;
    GlobalTensor<int32_t> grpGm;
    GlobalTensor<float> maskGm;
    GlobalTensor<half> oGm;
    sGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(s));
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(v));
    slotsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(slots));
    plenGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(plens));
    lensGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(lens));
    grpGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(grp));
    maskGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(mask));
    oGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(o));
    (void)v_scale;  // v_scale 改在 GrpAttnAsm 输出侧乘（per-channel 反量化）

    TPipe pipe;
    MatmulImpl<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, kPvBatchCfg> mm;
    AscendC::tiling::TCubeTiling *pvTiling =
        reinterpret_cast<AscendC::tiling::TCubeTiling *>(tilingData.cubePv);
    if (g_coreType == AIC) {
        mm.SetSubBlockIdx(0);
        mm.Init(pvTiling, &pipe);
    }

    // 每组按实际 W=nEndPad 从预计算表取 SoftMaxTiling（见 tiling.h 说明）
    const AscendC::tiling::SoftMaxTiling *smTilingByW =
        reinterpret_cast<const AscendC::tiling::SoftMaxTiling *>(tilingData.smTilingByW);
    // 每次 SoftMax 合并的 head 数（host 侧算好，tiling 与该 M 一致）
    const int32_t smHeads = (tilingData.smHeads == 0) ? 1 : static_cast<int32_t>(tilingData.smHeads);
    // 只对每个 head 的 kRows=8 个有效行做 softmax（kMP=16 的补齐行输出被 Asm 丢弃）
    const int32_t smRows = smHeads * chunkRows;
    // 合并 4 个 head 时 sF/pF 各 57KB（bls=224），gather 分块同时收窄以留在 UB 预算内
    const int32_t chunk = (smHeads >= 4 || gq > 1) ? 8 : kChunk;

    TQue<QuePosition::VECIN, 2> inQ;
    TQue<QuePosition::VECOUT, 2> outQ;   // gather 中转 / P 出口共用（双缓冲流水）
    TBuf<TPosition::VECCALC> maskBuf;
    TBuf<TPosition::VECCALC> sFBuf;
    TBuf<TPosition::VECCALC> lBuf;
    TBuf<TPosition::VECCALC> maxBuf;
    TBuf<TPosition::VECCALC> slotBuf;
    TBuf<TPosition::VECCALC> metaBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    const int32_t metaRows = groups * kBW * gq;
    const bool useMeta = (groups <= kMaxG) && (metaRows <= kMaxRows) && (metaRows > 0);
    const int32_t plenSlots = (groups + 7) & ~7;
    const int32_t grpSlots = (groups * kBW + 7) & ~7;
    const int32_t lensSlots = (metaRows + 7) & ~7;
    const int32_t metaInts = plenSlots + grpSlots + lensSlots;
    LocalTensor<int32_t> plensL, grpL, lensL;
    // 手动事件 ID 从 TPipe 事件池分配，避免与 TQue 内部事件冲突
    TEventID evM2S = 0, evVM3 = 0, evVM2 = 0, evM2V = 0, evSV = 0, evM3V = 0;
    if (g_coreType != AIC) {
        const int32_t gatherElems = chunk * kQkvW;
        const int32_t pElems = smRows * bls;
        pipe.InitBuffer(inQ, 2, gatherElems * sizeof(int8_t));
        pipe.InitBuffer(outQ, 2, (pElems > gatherElems ? pElems : gatherElems) * sizeof(half));
        // mask 只需覆盖 kRows 个有效行（+64 护栏容纳 FillWindow 分块尾部的 masked 地址）；
        // 行 kRows..kMP 是 cube 的 M 补齐行，不参与输出（Asm 丢弃），省出 UB 给 SoftMax tmp
        pipe.InitBuffer(maskBuf, (chunkRows * bls + 64) * sizeof(float));
        // 就地 SoftMax（src==dst 安全：ReduceMax 先读 src，Subs/Exp/Divs 逐元素）
        // 省一份 pF 缓冲，使 gq>1 时 smHeads=2 能进 UB。
        pipe.InitBuffer(sFBuf, pElems * sizeof(float));
        // sum/max 的 offset 以 reduceSize(=reduceM*8) 步进，整表上界为 M*8 个 float
        pipe.InitBuffer(lBuf, (smRows * 8 + 128) * sizeof(float));
        pipe.InitBuffer(maxBuf, (smRows * 8 + 128) * sizeof(float));
        pipe.InitBuffer(slotBuf, bls * sizeof(int32_t));
        pipe.InitBuffer(metaBuf, metaInts * sizeof(int32_t));
        pipe.InitBuffer(tmpBuf, tilingData.tmpBytes);
        evM2S = pipe.AllocEventID<HardEvent::MTE2_S>();
        evVM3 = pipe.AllocEventID<HardEvent::V_MTE3>();
        evVM2 = pipe.AllocEventID<HardEvent::V_MTE2>();
        evM2V = pipe.AllocEventID<HardEvent::MTE2_V>();
        evSV = pipe.AllocEventID<HardEvent::S_V>();
        evM3V = pipe.AllocEventID<HardEvent::MTE3_V>();
        if (useMeta) {
            LocalTensor<int32_t> meta = metaBuf.Get<int32_t>();
            plensL = meta[0];
            grpL = meta[plenSlots];
            lensL = meta[plenSlots + grpSlots];
            DataCopyExtParams extP{1, static_cast<uint32_t>(groups * sizeof(int32_t)), 0, 0, 0};
            DataCopyExtParams extG{1, static_cast<uint32_t>(groups * kBW * sizeof(int32_t)), 0, 0, 0};
            DataCopyExtParams extL{1, static_cast<uint32_t>(metaRows * sizeof(int32_t)), 0, 0, 0};
            DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            DataCopyPad(plensL, plenGm[0], extP, pad);
            DataCopyPad(grpL, grpGm[0], extG, pad);
            DataCopyPad(lensL, lensGm[0], extL, pad);
            SetFlag<HardEvent::MTE2_S>(evM2S);
            WaitFlag<HardEvent::MTE2_S>(evM2S);
        }
        // mask 的 -inf 底：只覆盖 kRows 个有效行（+64 护栏）
        LocalTensor<float> maskInit = maskBuf.Get<float>();
        Duplicate(maskInit, kNegInf, chunkRows * bls);
        SetFlag<HardEvent::V_MTE3>(evVM3);
        WaitFlag<HardEvent::V_MTE3>(evVM3);
    }

    const int32_t iters = (groups + blocks - 1) / blocks;
    // 不再需要清零空隙：布局「后缀在前 + 前缀紧随」后有效列连续，
    // cube 侧 SetTail 只读 [0,nEnd)，[nEnd, bls) 既不写也不读。
    for (int32_t it = 0; it < iters; ++it) {
        const int32_t g = blk + it * blocks;
        const bool active = (g < groups);
        // 每组独占一个 workspace 槽（AIV 跑在前面也不会覆盖 cube 还没读的 tile）
        const int32_t slot = it & 3;   // 与 host 的 4 槽布局一致
        __gm__ uint8_t *ws = reinterpret_cast<__gm__ uint8_t *>(workspace) +
                             (static_cast<int64_t>(blk) * tilingData.wsPerBlock +
                              static_cast<int64_t>(slot) * tilingData.wsPerIter);
        GlobalTensor<half> vTileGm;
        GlobalTensor<half> pGm;
        vTileGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(ws + tilingData.wsV));
        pGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(ws + tilingData.wsP));

        // 组内 4 个 beam 位的真实行号（-1 = 该位空缺）。packed 后缀布局（无 padding）：
        // 每行后缀长度 suf_j = lens[row] - plen（夹在 [0,kSM]），按行序紧排在
        // [0, sufTot)，前缀紧随 [sufTot, sufTot+nPre)，nEnd = sufTot + min(plen, bp)。
        // AIC/AIV 各算一遍（MIX 模式下两侧地址空间独立）。
        int32_t rowIn[kBW];
        int32_t suf[kBW];
        int32_t s0[kBW];
        int32_t nEnd = bls;
        int32_t plen = 0;
        int32_t sufTot = 0;
        int32_t nPre = 0;
        const bool useUbMeta = useMeta && (g_coreType != AIC);
        if (active) {
            for (int32_t j = 0; j < kBW; ++j) {
                rowIn[j] = useUbMeta ? grpL.GetValue(g * kBW + j)
                                     : grpGm.GetValue(g * kBW + j);
            }
            plen = useUbMeta ? plensL.GetValue(g) : plenGm.GetValue(g);
            nPre = (plen < bp) ? plen : bp;
            int32_t acc = 0;
            for (int32_t j = 0; j < kBW; ++j) {
                int32_t lv = 0;
                if (rowIn[j] >= 0) {
                    const int32_t li = rowIn[j] * gq + (gq - 1);
                    lv = useUbMeta ? lensL.GetValue(li) : lensGm.GetValue(li);
                }
                int32_t s = (rowIn[j] >= 0) ? (lv - plen) : 0;
                if (s < 0) {
                    s = 0;
                }
                if (s > kSM) {
                    s = kSM;
                }
                suf[j] = s;
                s0[j] = acc;
                acc += s;
            }
            sufTot = acc;
            nEnd = sufTot + nPre;
            if (nEnd < 1) {
                nEnd = 1;   // 图捕获 dummy（suf=0, plen=0）：保留 1 列有效填充槽位
            }
            if (nEnd > bls) {
                nEnd = bls;
            }
        }
        // P 紧凑行宽（cube K 维必须 16 对齐），V tile 尾部 [nEnd, nEndPad) 补零
        const int32_t nEndPad = (nEnd + 15) & ~15;

        if (active && (g_coreType != AIC)) {
            // ---- slots 一次性搬进 UB ----
            LocalTensor<int32_t> slotL = slotBuf.Get<int32_t>();
            DataCopy(slotL, slotsGm[static_cast<int64_t>(g) * bls], bls);
            SetFlag<HardEvent::MTE2_S>(evM2S);
            WaitFlag<HardEvent::MTE2_S>(evM2S);
            // ---- V gather（int8，每 token 1KB）+ int8→half cast ----
            constexpr int32_t kTokBlk = kQkvW / 32;  // int8: 每 token 32 个 32B 块
            for (int32_t t0 = 0; t0 < nEnd && (stage & 1); t0 += chunk) {
                {
                    const int32_t n = (nEnd - t0 < chunk) ? (nEnd - t0) : chunk;
                    LocalTensor<int8_t> t = inQ.AllocTensor<int8_t>();
                    int32_t c = 0;
                    while (c < n) {
                        const int32_t slot = slotL.GetValue(t0 + c);
                        int32_t d = 1;
                        if (c + 1 < n) {
                            const int32_t d1 = slotL.GetValue(t0 + c + 1) - slot;
                            // 解码步分配使同一 beam 跨步槽位呈常数步长（= 每步行数，
                            // 如 bs=256 时为 1024）；srcStride 上限 65535 个 32B 块 →
                            // d <= 2048。放宽到 2048 后后缀一次 DataCopy 搬多 token。
                            if (d1 > 0 && d1 <= 2048) {
                                d = d1;
                            }
                        }
                        int32_t runLen = 1;
                        if (d == 1) {
                            while (c + runLen < n && runLen < chunk &&
                                   slotL.GetValue(t0 + c + runLen) == slot + runLen) {
                                ++runLen;
                            }
                            DataCopy(t[c * kQkvW], vGm[static_cast<int64_t>(slot) * kQkvW],
                                     runLen * kQkvW);
                        } else {
                            while (c + runLen < n && runLen < 128 &&
                                   slotL.GetValue(t0 + c + runLen) == slot + runLen * d) {
                                ++runLen;
                            }
                            DataCopyParams p;
                            p.blockCount = static_cast<uint16_t>(runLen);
                            p.blockLen = static_cast<uint16_t>(kTokBlk);
                            p.srcStride = static_cast<uint16_t>((d - 1) * kTokBlk);
                            p.dstStride = 0;
                            DataCopy(t[c * kQkvW], vGm[static_cast<int64_t>(slot) * kQkvW], p);
                        }
                        c += runLen;
                    }
                    inQ.EnQue(t);
                    t = inQ.DeQue<int8_t>();
                    LocalTensor<half> od = outQ.AllocTensor<half>();
                    Cast(od, t, RoundMode::CAST_NONE, n * kQkvW);
                    outQ.EnQue(od);
                    inQ.FreeTensor(t);
                    od = outQ.DeQue<half>();
                    DataCopy(vTileGm[static_cast<int64_t>(t0) * kQkvW], od, n * kQkvW);
                    outQ.FreeTensor(od);
                }
            }
            // ---- V tile 尾部 [nEnd, nEndPad) 补零（避免 cube 读到未初始化的 NaN）----
            // outQ 容量 = max(pElems, chunk*kQkvW)，尾部最多 15 个 token（15KB）
            // 可能超出缓冲，按 chunk 分块清零（gq>1 时 chunk=8）。
            for (int32_t t0 = nEnd; t0 < nEndPad; t0 += chunk) {
                const int32_t n = (nEndPad - t0 < chunk) ? (nEndPad - t0) : chunk;
                LocalTensor<half> z = outQ.AllocTensor<half>();
                Duplicate(z, static_cast<half>(0.0f), n * kQkvW);
                outQ.EnQue(z);
                z = outQ.DeQue<half>();
                DataCopy(vTileGm[static_cast<int64_t>(t0) * kQkvW], z, n * kQkvW);
                outQ.FreeTensor(z);
            }
            // ---- 逐 chunk：搬 mask → softmax → 写 P_chunk（V tile 组内共享）----
            const int32_t W = nEndPad;
            LocalTensor<float> mask = maskBuf.Get<float>();
            LocalTensor<float> sF = sFBuf.Get<float>();
            DataCopyParams sLoad;
            sLoad.blockCount = static_cast<uint16_t>(chunkRows);
            sLoad.blockLen = static_cast<uint16_t>(W * sizeof(float) / 32);
            sLoad.srcStride = static_cast<uint16_t>((bls - W) * sizeof(float) / 32);
            sLoad.dstStride = 0;
            for (int32_t c = 0; c < chunks; ++c) {
                const int64_t gc = static_cast<int64_t>(g) * chunks + c;
                const int64_t pOff = static_cast<int64_t>(c) * pChunkElems;
                if (stage & 8) {
                    if (tilingData.maskFromGm != 0) {
                        SetFlag<HardEvent::V_MTE2>(evVM2);
                        WaitFlag<HardEvent::V_MTE2>(evVM2);
                        DataCopyParams mLoad;
                        mLoad.blockCount = static_cast<uint16_t>(chunkRows);
                        mLoad.blockLen = static_cast<uint16_t>(W * sizeof(float) / 32);
                        mLoad.srcStride = static_cast<uint16_t>((bls - W) * sizeof(float) / 32);
                        mLoad.dstStride = 0;
                        const int64_t maskOff =
                            (static_cast<int64_t>(g) * maskRowsPerGroup +
                             static_cast<int64_t>(c) * chunkRows) * bls;
                        DataCopy(mask, maskGm[maskOff], mLoad);
                        SetFlag<HardEvent::MTE2_V>(evM2V);
                        WaitFlag<HardEvent::MTE2_V>(evM2V);
                    } else {
                        SetFlag<HardEvent::S_V>(evSV);
                        WaitFlag<HardEvent::S_V>(evSV);
                        Duplicate(mask, kNegInf, chunkRows * W);
                        for (int32_t r = 0; r < chunkRows; ++r) {
                            const int32_t jql = r / kRows;
                            const int32_t b = (r % kRows) / kHeads;
                            const int32_t jq = c * chunkQ + jql;
                            if (rowIn[b] < 0) {
                                continue;
                            }
                            int32_t lv = 0;
                            if (useMeta) {
                                lv = lensL.GetValue(rowIn[b] * gq + jq);
                            } else {
                                lv = lensGm.GetValue(rowIn[b] * gq + jq);
                            }
                            int32_t sj = lv - plen;
                            if (sj < 0) {
                                sj = 0;
                            }
                            if (sj > kSM) {
                                sj = kSM;
                            }
                            FillWindow(mask[r * W], sufTot, sufTot + nPre, 0.0f);
                            FillWindow(mask[r * W], s0[b], s0[b] + sj, 0.0f);
                        }
                        SetFlag<HardEvent::V_MTE3>(evVM3);
                        WaitFlag<HardEvent::V_MTE3>(evVM3);
                    }
                }
                SetFlag<HardEvent::MTE3_V>(evM3V);
                for (int32_t h0 = 0; h0 < kKVH && (stage & 2); h0 += smHeads) {
                    const int32_t n = (kKVH - h0 < smHeads) ? (kKVH - h0) : smHeads;
                    const int32_t rows = n * chunkRows;
                    const int32_t elems = rows * W;
                    for (int32_t hh = 0; hh < n; ++hh) {
                        DataCopy(sF[hh * chunkRows * W],
                                 sGm[(gc * kKVH + h0 + hh) * mChunk * bls], sLoad);
                    }
                    SetFlag<HardEvent::MTE2_V>(evM2V);
                    WaitFlag<HardEvent::MTE2_V>(evM2V);
                    for (int32_t hh = 0; hh < n; ++hh) {
                        Muls(sF[hh * chunkRows * W], sF[hh * chunkRows * W], scale,
                             chunkRows * W);
                        Add(sF[hh * chunkRows * W], sF[hh * chunkRows * W], mask,
                            chunkRows * W);
                    }
                    const SoftMaxShapeInfo shapeN{
                        static_cast<uint32_t>(rows), static_cast<uint32_t>(W),
                        static_cast<uint32_t>(rows), static_cast<uint32_t>(W)};
                    int32_t widx = (W >> 4) - 1;
                    if (widx < 0) {
                        widx = 0;
                    } else if (widx > 15) {
                        widx = 15;
                    }
                    SoftMax<float, false, false>(sF, lBuf.Get<float>(), maxBuf.Get<float>(),
                                                 sF, tmpBuf.Get<uint8_t>(), smTilingByW[widx], shapeN);
                    WaitFlag<HardEvent::MTE3_V>(evM3V);
                    LocalTensor<half> pB = outQ.AllocTensor<half>();
                    Cast(pB, sF, RoundMode::CAST_RINT, elems);
                    // 就地 softmax 后 Cast 读 sF；必须等 Cast 完成才允许下一 head 的 S 载入覆盖 sF
                    SetFlag<HardEvent::V_MTE2>(evVM2);
                    WaitFlag<HardEvent::V_MTE2>(evVM2);
                    outQ.EnQue(pB);
                    pB = outQ.DeQue<half>();
                    for (int32_t hh = 0; hh < n; ++hh) {
                        DataCopy(pGm[pOff + static_cast<int64_t>(h0 + hh) * mChunk * W],
                                 pB[hh * chunkRows * W], chunkRows * W);
                    }
                    SetFlag<HardEvent::MTE3_V>(evM3V);
                    outQ.FreeTensor(pB);
                }
                WaitFlag<HardEvent::MTE3_V>(evM3V);
                SetFlag<HardEvent::V_MTE3>(evVM3);
                WaitFlag<HardEvent::V_MTE3>(evVM3);
            }
        }

        if (active && (g_coreType != AIC) && (stage & 4)) {
            // P 写回 MTE3 完成后通知同 block 的 AIC 做 P·V
            CrossCoreSetFlag<0x2, PIPE_MTE3>(static_cast<uint16_t>(it));
        }
        if (active && (g_coreType == AIC) && (stage & 4)) {
            CrossCoreWaitFlag(static_cast<uint16_t>(it));
            // ---- 每 chunk 每 mmBatch 个 head 一次 IterateBatch（M=mChunk） ----
            const int32_t mmBatch =
                (tilingData.mmBatch == 0) ? 4 : static_cast<int32_t>(tilingData.mmBatch);
            for (int32_t c = 0; c < chunks; ++c) {
                const int64_t gc = static_cast<int64_t>(g) * chunks + c;
                const int64_t pOff = static_cast<int64_t>(c) * pChunkElems;
                for (int32_t h0 = 0; h0 < kKVH; h0 += mmBatch) {
                    mm.SetTail(mChunk, kD, nEndPad);
                    mm.SetTensorA(
                        pGm[pOff + static_cast<int64_t>(h0) * mChunk * nEndPad], false);
                    mm.SetTensorB(vTileGm[h0 * kD], false);
                    mm.SetBatchNum(mmBatch, mmBatch);
                    mm.IterateBatch(
                        oGm[(gc * kKVH + h0) * mChunk * kD], false, 0, false, 0, 0, 0);
                }
            }
        }
    }
    if (g_coreType == AIC) {
        mm.End();
    }
}
