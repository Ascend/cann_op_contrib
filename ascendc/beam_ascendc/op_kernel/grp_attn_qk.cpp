// GrpAttnQk：beam 组 page1 decode attention 的第一段（gather K + 每 kv head 的 Q·K^T）。
//
// 每组一个 block 轮转：先把 q 的 8 行（BW×heads）按 [kvh][16][128] 落 staging，
// 再把组内有效列 [0, nEnd) 的 K（int8 存储，每 token 1KB）搬进 UB、cast 回 half
// 按 [kvh][bls][128] 逐 head 连续写 GM tile，然后 8 个 kv head 用一次
// IterateBatch 批处理 cube matmul（每组 1 条 KFC 消息，规避逐次 ~1.4us 固定开销），
// 输出 S[G][KVH][16][BLS] fp32。q_scale（含 k_scale/sqrt(D)）在 q staging 时乘入。
//
// tiling.stage 位掩码用于隔离调试：bit0=q staging，bit1=K gather，bit2=matmul。
#include "kernel_operator.h"
#include <cstdint>
#include "grp_attn_qk_tiling.h"
#include "adv_api/matmul_intf.h"

using namespace AscendC;

namespace {
constexpr int32_t kH = 16;       // q head 数
constexpr int32_t kKVH = 8;      // kv head 数
constexpr int32_t kD = 128;      // head_dim
constexpr int32_t kBW = 4;       // beam 宽
constexpr int32_t kHeads = 2;    // 每 kv head 的 q head 数
constexpr int32_t kRows = kBW * kHeads;  // 每个 query 的行数（8）
constexpr int32_t kMP = 16;      // M 补到 16（cube 最小 M）
constexpr int32_t kSM = 24;
constexpr int32_t kQkvW = kKVH * kD;   // 每 token 的 K 元素数（1024）
constexpr int32_t kChunk = 12;   // K 搬运每块 token 数（int8 16KB，cast 后 32KB，双缓冲）
// 元数据预载上限（覆盖 _ASC_CAP=512 组 / 2048 行）；超出则回退 GM 标量读
constexpr int32_t kMaxG = 512;
constexpr int32_t kMaxRows = 2048;
}  // namespace

// cube 用 fp16：910B 不支持 int8→bf16 直转，改 fp16 后 K 只需 int8→half 一次 cast。
// B 用 BSNGD 布局：[S=bls][B=1][N=KVH][G=1][D=128] 正好是 token-major 的
// [bls][KVH*D]（行宽 1024、head 间 stride 128），无需 AIV 重排即可 IterateBatch。
using A_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, half, false, LayoutMode::NORMAL>;
using B_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, half, true, LayoutMode::BSNGD>;
using C_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, float, false, LayoutMode::NORMAL>;
using BIAS_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, float, false, LayoutMode::NORMAL>;
__aicore__ constexpr MatmulConfig MakeQkBatchCfg()
{
    MatmulConfig c = CFG_NORM;
    c.isBiasBatch = false;
    return c;
}
constexpr MatmulConfig kQkBatchCfg = MakeQkBatchCfg();

extern "C" __global__ __aicore__ void grp_attn_qk(GM_ADDR q, GM_ADDR k, GM_ADDR slots,
                                                  GM_ADDR grp, GM_ADDR plens, GM_ADDR lens,
                                                  GM_ADDR q_scale, GM_ADDR s,
                                                  GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    REGISTER_TILING_DEFAULT(GrpAttnQkTilingData);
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
    const int32_t bp = bls - kBW * kSM;
    const int32_t blocks = static_cast<int32_t>(GetBlockNum());
    const int32_t blk = static_cast<int32_t>(GetBlockIdx());
    const uint32_t stage = tilingData.stage;

    GlobalTensor<bfloat16_t> qGm;
    GlobalTensor<int8_t> kGm;
    GlobalTensor<int32_t> slotsGm;
    GlobalTensor<int32_t> grpGm;
    GlobalTensor<int32_t> plenGm;
    GlobalTensor<int32_t> lensGm;
    GlobalTensor<float> qScaleGm;
    GlobalTensor<float> sGm;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q));
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(k));
    slotsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(slots));
    grpGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(grp));
    plenGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(plens));
    lensGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(lens));
    qScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(q_scale));
    sGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(s));

    const int64_t qStageElems = static_cast<int64_t>(kKVH) * mChunk * kD;
    const int64_t kTileElems = static_cast<int64_t>(bls) * kQkvW;
    const int64_t perIter = static_cast<int64_t>(chunks) * qStageElems + kTileElems;
    __gm__ half *wsBase = reinterpret_cast<__gm__ half *>(workspace);
    GlobalTensor<half> qStageGm;
    GlobalTensor<half> kTileGm;

    TPipe pipe;
    Matmul<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, kQkBatchCfg> mm;
    AscendC::tiling::TCubeTiling *cubeTiling =
        reinterpret_cast<AscendC::tiling::TCubeTiling *>(tilingData.cube);
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, cubeTiling);

    TQue<QuePosition::VECIN, 2> kInQ;
    TQue<QuePosition::VECOUT, 2> kOutQ;
    TBuf<TPosition::VECCALC> qTileBuf, castFloatBuf, qScaleBuf, qHalfBuf, slotBuf, metaBuf;
    const int32_t rows = static_cast<int32_t>(tilingData.rows);
    const bool useMeta = (groups <= kMaxG) && (rows <= kMaxRows) && (rows > 0);
    // 手动事件 ID 必须从 TPipe 事件池分配：TQue 内部也用 AllocEventID，
    // 直接用 EVENT_ID0 会与其冲突（上一轮 FreeTensor 留下的陈旧标志导致
    // q staging 的 MTE3/V 同步失效）。
    TEventID evVM = 0, evM3V = 0, evM2V = 0, evVM3 = 0;
    const int32_t plenSlots = (groups + 7) & ~7;
    const int32_t grpSlots = (groups * kBW + 7) & ~7;
    const int32_t lensSlots = (rows + 7) & ~7;
    const int32_t metaInts = plenSlots + grpSlots + lensSlots;
    LocalTensor<int32_t> plensL, grpL, lensL;
    if (g_coreType != AIC) {
        pipe.InitBuffer(qTileBuf, kBW * kH * kD * sizeof(bfloat16_t));   // 16KB
        pipe.InitBuffer(castFloatBuf, kBW * kH * kD * sizeof(float));    // 32KB（兼作清零缓冲）
        pipe.InitBuffer(qScaleBuf, kH * kD * sizeof(float));             // 8KB（4 行共享）
        pipe.InitBuffer(qHalfBuf, kBW * kH * kD * sizeof(half));         // 16KB
        pipe.InitBuffer(kInQ, 2, kChunk * kQkvW * sizeof(int8_t));       // 2×16KB
        pipe.InitBuffer(kOutQ, 2, kChunk * kQkvW * sizeof(half));        // 2×32KB
        pipe.InitBuffer(slotBuf, bls * sizeof(int32_t));                 // 1.4KB
        // plens/grp/lens 一次 MTE2 预载进 UB：逐组标量读 GM 延迟高，
        // 每组 9 次 GetValue 实测占 QK 层耗 ~14us；预载后标量读 UB。
        pipe.InitBuffer(metaBuf, metaInts * sizeof(int32_t));
        if (useMeta) {
            LocalTensor<int32_t> meta = metaBuf.Get<int32_t>();
            plensL = meta[0];
            grpL = meta[plenSlots];
            lensL = meta[plenSlots + grpSlots];
            DataCopyExtParams extP{1, static_cast<uint32_t>(groups * sizeof(int32_t)), 0, 0, 0};
            DataCopyExtParams extG{1, static_cast<uint32_t>(groups * kBW * sizeof(int32_t)), 0, 0, 0};
            DataCopyExtParams extL{1, static_cast<uint32_t>(rows * sizeof(int32_t)), 0, 0, 0};
            DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            DataCopyPad(plensL, plenGm[0], extP, pad);
            DataCopyPad(grpL, grpGm[0], extG, pad);
            DataCopyPad(lensL, lensGm[0], extL, pad);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        }
        LocalTensor<float> qScaleL0 = qScaleBuf.Get<float>();
        DataCopy(qScaleL0, qScaleGm[0], kH * kD);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        // 4 个槽位的 q staging 区清零一次：cube M=16 的补齐行（8..15）恒为 0
        LocalTensor<half> zeroHalf = castFloatBuf.Get<half>();
        Duplicate(zeroHalf, static_cast<half>(0.0f), kKVH * kMP * kD);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (gq == 1) {
            for (int32_t sl = 0; sl < 4; ++sl) {
                qStageGm.SetGlobalBuffer(wsBase + static_cast<int64_t>(blk) * 4 * perIter +
                                         static_cast<int64_t>(sl) * perIter);
                DataCopy(qStageGm, zeroHalf, kKVH * kMP * kD);
            }
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        evVM = pipe.AllocEventID<HardEvent::V_MTE2>();
        evM3V = pipe.AllocEventID<HardEvent::MTE3_V>();
        evM2V = pipe.AllocEventID<HardEvent::MTE2_V>();
        evVM3 = pipe.AllocEventID<HardEvent::V_MTE3>();
    }
    DataCopyParams qWrite;
    qWrite.blockCount = static_cast<uint16_t>(kKVH);
    qWrite.blockLen = static_cast<uint16_t>(kHeads * kD * sizeof(half) / 32);
    qWrite.srcStride = 0;
    qWrite.dstStride = static_cast<uint16_t>((mChunk * kD - kHeads * kD) * sizeof(half) / 32);

    const int32_t iters = (groups + blocks - 1) / blocks;
    for (int32_t it = 0; it < iters; ++it) {
        const int32_t g = blk + it * blocks;
        const bool active = (g < groups);
        const int32_t slot = it & 3;
        qStageGm.SetGlobalBuffer(wsBase + static_cast<int64_t>(blk) * 4 * perIter +
                                 static_cast<int64_t>(slot) * perIter);
        kTileGm.SetGlobalBuffer(wsBase + static_cast<int64_t>(blk) * 4 * perIter +
                                static_cast<int64_t>(slot) * perIter +
                                static_cast<int64_t>(chunks) * qStageElems);
        int32_t nEnd = bls;
        int32_t rowIn[kBW];
        for (int32_t j = 0; j < kBW; ++j) {
            rowIn[j] = 0;
        }
        if (active) {
            const int32_t p = useMeta ? plensL.GetValue(g) : plenGm.GetValue(g);
            const int32_t nPre = (p < bp) ? p : bp;
            int32_t sufTot = 0;
            for (int32_t j = 0; j < kBW; ++j) {
                const int32_t r =
                    useMeta ? grpL.GetValue(g * kBW + j) : grpGm.GetValue(g * kBW + j);
                rowIn[j] = r;
                if (r >= 0) {
                    const int32_t li = r * gq + (gq - 1);
                    const int32_t lv = useMeta ? lensL.GetValue(li) : lensGm.GetValue(li);
                    int32_t s = lv - p;
                    if (s < 0) {
                        s = 0;
                    }
                    if (s > kSM) {
                        s = kSM;
                    }
                    sufTot += s;
                }
            }
            nEnd = sufTot + nPre;
            if (nEnd < 1) {
                nEnd = 1;
            }
            if (nEnd > bls) {
                nEnd = bls;
            }
        }
        if (active && (g_coreType != AIC) && (stage & 1)) {
            // 1) q staging：bf16 → float → 乘 q_scale → half，写 [KVH][16][128] 前 8 行
            SetFlag<HardEvent::V_MTE2>(evVM);
            WaitFlag<HardEvent::V_MTE2>(evVM);
            SetFlag<HardEvent::MTE3_V>(evM3V);
            WaitFlag<HardEvent::MTE3_V>(evM3V);
            LocalTensor<bfloat16_t> tile = qTileBuf.Get<bfloat16_t>();
            LocalTensor<float> qf = castFloatBuf.Get<float>();
            LocalTensor<float> qScaleL = qScaleBuf.Get<float>();
            LocalTensor<half> qHalf = qHalfBuf.Get<half>();
            for (int32_t c = 0; c < chunks; ++c) {
                for (int32_t jql = 0; jql < chunkQ; ++jql) {
                    const int32_t jq = c * chunkQ + jql;
                    SetFlag<HardEvent::V_MTE2>(evVM);
                    WaitFlag<HardEvent::V_MTE2>(evVM);
                    SetFlag<HardEvent::MTE3_V>(evM3V);
                    WaitFlag<HardEvent::MTE3_V>(evM3V);
                    for (int32_t j = 0; j < kBW; ++j) {
                        const int32_t row = (rowIn[j] < 0) ? 0 : (rowIn[j] * gq + jq);
                        DataCopy(tile[j * kH * kD],
                                 qGm[static_cast<int64_t>(row) * kH * kD], kH * kD);
                    }
                    SetFlag<HardEvent::MTE2_V>(evM2V);
                    WaitFlag<HardEvent::MTE2_V>(evM2V);
                    Cast(qf, tile, RoundMode::CAST_NONE, kBW * kH * kD);
                    for (int32_t j = 0; j < kBW; ++j) {
                        Mul(qf[j * kH * kD], qf[j * kH * kD], qScaleL, kH * kD);
                    }
                    Cast(qHalf, qf, RoundMode::CAST_RINT, kBW * kH * kD);
                    SetFlag<HardEvent::V_MTE3>(evVM3);
                    WaitFlag<HardEvent::V_MTE3>(evVM3);
                    for (int32_t j = 0; j < kBW; ++j) {
                        DataCopy(qStageGm[static_cast<int64_t>(c) * qStageElems +
                                          jql * kRows * kD + j * kHeads * kD],
                                 qHalf[j * kH * kD], qWrite);
                    }
                }
            }
        }
        if (active && (g_coreType != AIC) && (stage & 2)) {
            // 2) K gather（int8，每 token 1KB）+ int8→half cast 写 staging
            //    TQue 双缓冲（chunk=8）：MTE2 / Cast / MTE3 三段流水重叠
            constexpr int32_t kTokBlk = kQkvW / 32;
            LocalTensor<int32_t> slotL = slotBuf.Get<int32_t>();
            DataCopy(slotL, slotsGm[static_cast<int64_t>(g) * bls], bls);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            for (int32_t t0 = 0; t0 < nEnd; t0 += kChunk) {
                const int32_t n = (nEnd - t0 < kChunk) ? (nEnd - t0) : kChunk;
                LocalTensor<int8_t> gbuf = kInQ.AllocTensor<int8_t>();
                int32_t c = 0;
                while (c < n) {
                    const int32_t slotK = slotL.GetValue(t0 + c);
                    int32_t d = 1;
                    if (c + 1 < n) {
                        const int32_t d1 = slotL.GetValue(t0 + c + 1) - slotK;
                        // 解码步分配使同一 beam 跨步槽位呈常数步长（= 每步行数，
                        // 如 bs=256 时为 1024）；srcStride 上限 65535 个 32B 块 →
                        // d <= 2048。放宽到 2048 后后缀一次 DataCopy 搬多 token。
                        if (d1 > 0 && d1 <= 2048) {
                            d = d1;
                        }
                    }
                    int32_t runLen = 1;
                    if (d == 1) {
                        while (c + runLen < n && runLen < kChunk &&
                               slotL.GetValue(t0 + c + runLen) == slotK + runLen) {
                            ++runLen;
                        }
                        DataCopy(gbuf[c * kQkvW], kGm[static_cast<int64_t>(slotK) * kQkvW],
                                 runLen * kQkvW);
                    } else {
                        while (c + runLen < n && runLen < 128 &&
                               slotL.GetValue(t0 + c + runLen) == slotK + runLen * d) {
                            ++runLen;
                        }
                        DataCopyParams p;
                        p.blockCount = static_cast<uint16_t>(runLen);
                        p.blockLen = static_cast<uint16_t>(kTokBlk);
                        p.srcStride = static_cast<uint16_t>((d - 1) * kTokBlk);
                        p.dstStride = 0;
                        DataCopy(gbuf[c * kQkvW], kGm[static_cast<int64_t>(slotK) * kQkvW], p);
                    }
                    c += runLen;
                }
                kInQ.EnQue(gbuf);
                gbuf = kInQ.DeQue<int8_t>();
                LocalTensor<half> kHalf = kOutQ.AllocTensor<half>();
                Cast(kHalf, gbuf, RoundMode::CAST_NONE, n * kQkvW);
                kOutQ.EnQue(kHalf);
                kInQ.FreeTensor(gbuf);
                kHalf = kOutQ.DeQue<half>();
                DataCopy(kTileGm[static_cast<int64_t>(t0) * kQkvW], kHalf, n * kQkvW);
                kOutQ.FreeTensor(kHalf);
            }
        }
        // MIX 1:1 下 Matmul 走 KFC：AIC 只运行 REGIST_MATMUL_OBJ 的 server 循环，
        // 不执行用户代码；KFC PostMessage 自带 PipeBarrier<MTE3>，天然排在
        // staging 的 MTE3 写之后，无需额外标量等待或 CrossCore 旗标。
        if (active && (stage & 4)) {
            // 3) 每 mmBatch 个 kv head 一次 IterateBatch（1 条 KFC 消息）：B 用 BSNGD
            //    布局直接吃 token-major 的 kTile；A/C NORMAL，
            //    A 头间 stride=16*128，B 头间 stride=128（默认由布局推导）。
            const int32_t mmBatch =
                (tilingData.mmBatch == 0) ? 4 : static_cast<int32_t>(tilingData.mmBatch);
            for (int32_t c = 0; c < chunks; ++c) {
                const int64_t gc = static_cast<int64_t>(g) * chunks + c;
                for (int32_t h0 = 0; h0 < kKVH; h0 += mmBatch) {
                    mm.SetTail(mChunk, nEnd, kD);
                    mm.SetTensorA(
                        qStageGm[static_cast<int64_t>(c) * qStageElems +
                                 h0 * mChunk * kD],
                        false);
                    mm.SetTensorB(kTileGm[h0 * kD], true);
                    mm.IterateBatch<false>(
                        sGm[(gc * kKVH + h0) * mChunk * bls],
                        mmBatch, mmBatch, false, 0, 0);
                }
            }
        }
    }
}
