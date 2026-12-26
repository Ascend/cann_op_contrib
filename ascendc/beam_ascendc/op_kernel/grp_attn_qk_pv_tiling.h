// GrpAttnQkPv：decode beam 组注意力 QK + PV 合并单 MIX kernel 的 host/kernel 共享 tiling。
#ifndef GRP_ATTN_QK_PV_TILING_H
#define GRP_ATTN_QK_PV_TILING_H
#include <cstdint>

struct GrpAttnQkPvTilingData {
    uint32_t groups;
    uint32_t bls;
    uint32_t blocks;
    uint32_t rows;
    uint32_t gq;
    uint32_t chunks;
    uint32_t chunkQ;
    uint32_t mChunk;
    uint32_t mmBatch;
    uint32_t qkStage;
    uint32_t pvStage;
    uint32_t qkWsBytes;
    uint32_t tmpBytes;
    uint32_t wsPerBlock;
    uint32_t wsPerIter;
    uint32_t wsP;
    uint32_t wsV;
    uint32_t smHeads;
    uint32_t maskFromGm;
    uint32_t outBs;
    float scale;
    uint8_t cubeQk[256];
    uint8_t cubePv[256];
};

#endif  // GRP_ATTN_QK_PV_TILING_H
