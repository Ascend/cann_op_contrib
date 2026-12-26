// GrpAttnAsm：把 P·V 的 O[G][8][16][1024]half 拼成 out[rows][2048] bf16（纯向量）。
//
// 每组：8 个 kv head × 8 个有效行（行跨步 1024，每行前 128 有效）读回，
// half→float→乘 v_scale（per-channel 反量化）→bf16 后拼进 4×2048 的组 tile，
// 最后按 grp 行映射写 4 行（空缺位写哨兵行）。
// 优化：把 8 个 head 的搬运/Cast 合并成整组一次（1 次 MTE2_V 同步、2 次 Cast 覆盖
// 8192 元素），替代原先每 head 一次串行「搬→同步→双 Cast→拼装」。
#include "kernel_operator.h"
#include "grp_attn_pv_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t kKVH = 8;
constexpr int32_t kD = 128;
constexpr int32_t kBW = 4;
constexpr int32_t kHeads = 2;
constexpr int32_t kMP = 16;
constexpr int32_t kRows = kBW * kHeads;   // 8 个有效行/head
constexpr int32_t kHeadElems = kRows * kD;  // 1024 元素/head（8 行×128）
constexpr int32_t kAllElems = kKVH * kHeadElems;  // 8192 元素/组
constexpr int32_t kStride = kKVH * kD;
constexpr int32_t kOutRow = 16 * 128;
}  // namespace

extern "C" __global__ __aicore__ void grp_attn_asm(GM_ADDR o, GM_ADDR grp, GM_ADDR v_scale,
                                                   GM_ADDR gq_meta, GM_ADDR out,
                                                   GM_ADDR workspace, GM_ADDR tiling)
{
    // 纯向量算子（无 cube）：显式声明 AIV_ONLY，host 就能开满 40 个 vector 核
    // （默认按 MIX 1:1 跑只用到 20 个，等于白扔一半 AIV）。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(GrpAttnAsmTilingData);
    GET_TILING_DATA(tilingData, tiling);

    const int32_t groups = static_cast<int32_t>(tilingData.groups);
    const int32_t blocks = static_cast<int32_t>(GetBlockNum());
    const int32_t blk = static_cast<int32_t>(GetBlockIdx());
    const int32_t bs = static_cast<int32_t>(tilingData.bs);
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

    GlobalTensor<half> oGm;
    GlobalTensor<int32_t> grpGm;
    GlobalTensor<float> vScaleGm;
    GlobalTensor<bfloat16_t> outGm;
    oGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(o));
    grpGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(grp));
    vScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(v_scale));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out));

    TPipe pipe;
    TQue<QuePosition::VECOUT, 1> tileQ;
    TBuf<TPosition::VECCALC> oAllBuf;
    TBuf<TPosition::VECCALC> castFloatBuf;
    TBuf<TPosition::VECCALC> castBfBufA;
    TBuf<TPosition::VECCALC> castBfBufB;
    TBuf<TPosition::VECCALC> vScaleBuf;
    pipe.InitBuffer(tileQ, 1, kBW * kOutRow * sizeof(bfloat16_t));
    pipe.InitBuffer(oAllBuf, kAllElems * sizeof(half));
    pipe.InitBuffer(castFloatBuf, kAllElems * sizeof(float));
    pipe.InitBuffer(castBfBufA, kAllElems * sizeof(bfloat16_t));
    pipe.InitBuffer(castBfBufB, kAllElems * sizeof(bfloat16_t));
    pipe.InitBuffer(vScaleBuf, kAllElems * sizeof(float));
    LocalTensor<half> oAll = oAllBuf.Get<half>();
    LocalTensor<float> of = castFloatBuf.Get<float>();
    LocalTensor<bfloat16_t> obA = castBfBufA.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> obB = castBfBufB.Get<bfloat16_t>();
    // per-channel 反量化 scale（[KVH][kRows][D] 已按行复制，与 of 布局一致）
    LocalTensor<float> vScaleL = vScaleBuf.Get<float>();
    DataCopy(vScaleL, vScaleGm[0], kAllElems);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

    const int32_t iters = (groups + blocks - 1) / blocks;
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    int32_t bufIdx = 0;
    for (int32_t it = 0; it < iters; ++it) {
        const int32_t g = blk + it * blocks;
        if (g >= groups) {
            break;
        }
        int32_t rowIn[kBW];
        for (int32_t j = 0; j < kBW; ++j) {
            rowIn[j] = grpGm.GetValue(g * kBW + j);
        }
        // 快路径：4 行在 q/out 行序里连续（g*4..g*4+3 或任意等步长 1），
        // 直接把每组 8 个 head 的 [4 行×2 qhead×128] 结果按 dst 行跨步写入
        // outGm（每 head 一条 DataCopy），省掉组内 tile 拼装与二次搬运。
        const bool contig = (rowIn[0] >= 0) && (rowIn[1] == rowIn[0] + 1) &&
                            (rowIn[2] == rowIn[0] + 2) &&
                            (rowIn[3] == rowIn[0] + 3);
        const bool allPad = (rowIn[0] < 0) && (rowIn[1] < 0) &&
                            (rowIn[2] < 0) && (rowIn[3] < 0);
        if (allPad) {
            continue;
        }
        constexpr uint16_t kCopyBlkLen =
            static_cast<uint16_t>((kHeads * kD * sizeof(bfloat16_t)) / 32);
        constexpr uint16_t kCopyDstStride = static_cast<uint16_t>(
            ((kOutRow - kHeads * kD) * sizeof(bfloat16_t)) / 32);
        DataCopyParams cp;
        cp.blockCount = static_cast<uint16_t>(kBW);
        cp.blockLen = kCopyBlkLen;
        cp.srcStride = 0;
        cp.dstStride = kCopyDstStride;
        const uint16_t directDstStride = static_cast<uint16_t>(
            (gq * kOutRow - kHeads * kD) * sizeof(bfloat16_t) / 32);
        for (int32_t c = 0; c < chunks; ++c) {
            const int64_t gc = static_cast<int64_t>(g) * chunks + c;
            for (int32_t jql = 0; jql < chunkQ; ++jql) {
                const int32_t jq = c * chunkQ + jql;
                if (contig) {
                    const bool curA = ((bufIdx & 1) == 0);
                    const event_t evB = curA ? EVENT_ID0 : EVENT_ID1;
                    LocalTensor<bfloat16_t> ob = curA ? obA : obB;
                    bufIdx += 1;
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    DataCopy(oAll[0],
                             oGm[gc * kKVH * mChunk * kD + jql * kRows * kD],
                             DataCopyParams{
                                 static_cast<uint16_t>(kKVH),
                                 static_cast<uint16_t>(kHeadElems * sizeof(half) / 32),
                                 static_cast<uint16_t>((mChunk * kD - kHeadElems) * sizeof(half) / 32),
                                 0});
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    Cast(of, oAll, RoundMode::CAST_NONE, kAllElems);
                    Mul(of, of, vScaleL, kAllElems);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_V>(evB);
                    Cast(ob, of, RoundMode::CAST_RINT, kAllElems);
                    SetFlag<HardEvent::V_MTE3>(evB);
                    WaitFlag<HardEvent::V_MTE3>(evB);
                    const int64_t baseRow =
                        static_cast<int64_t>(rowIn[0]) * gq + jq;
                    for (int32_t h = 0; h < kKVH; ++h) {
                        DataCopyParams dp;
                        dp.blockCount = static_cast<uint16_t>(kBW);
                        dp.blockLen = kCopyBlkLen;
                        dp.srcStride = 0;
                        dp.dstStride = directDstStride;
                        DataCopy(outGm[baseRow * kOutRow + h * kHeads * kD],
                                 ob[h * kHeadElems], dp);
                    }
                    SetFlag<HardEvent::MTE3_V>(evB);
                    continue;
                }
                LocalTensor<bfloat16_t> outTile = tileQ.AllocTensor<bfloat16_t>();
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                DataCopy(oAll[0],
                         oGm[gc * kKVH * mChunk * kD + jql * kRows * kD],
                         DataCopyParams{static_cast<uint16_t>(kKVH),
                                        static_cast<uint16_t>(kHeadElems * sizeof(half) / 32),
                                        static_cast<uint16_t>((mChunk * kD - kHeadElems) * sizeof(half) / 32),
                                        0});
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(of, oAll, RoundMode::CAST_NONE, kAllElems);
                Mul(of, of, vScaleL, kAllElems);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                Cast(obA, of, RoundMode::CAST_RINT, kAllElems);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                for (int32_t h = 0; h < kKVH; ++h) {
                    DataCopy(outTile[h * kHeads * kD], obA[h * kHeadElems], cp);
                }
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                tileQ.EnQue(outTile);
                outTile = tileQ.DeQue<bfloat16_t>();
                for (int32_t j = 0; j < kBW; ++j) {
                    const int32_t dst =
                        (rowIn[j] >= 0) ? (rowIn[j] * gq + jq) : bs;
                    DataCopy(outGm[static_cast<int64_t>(dst) * kOutRow],
                             outTile[j * kOutRow], kOutRow);
                }
                tileQ.FreeTensor(outTile);
            }
        }
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
