// GrpAttnQk 的 host/kernel 共享 tiling。
#ifndef GRP_ATTN_QK_TILING_H
#define GRP_ATTN_QK_TILING_H
#include <cstdint>

struct GrpAttnQkTilingData {
    uint32_t groups;    // beam 组数
    uint32_t bls;       // 每组槽位列数（BP + BW*SM）
    uint32_t blocks;    // 使用核数
    uint32_t wsBytes;   // workspace 字节数
    uint32_t stage;     // 0=只跑 staging+gather，1=含 matmul（隔离调试）
    uint32_t rows;      // lens 张量行数（kernel 预载元数据到 UB 用）
    uint32_t mmBatch;   // 每次 IterateBatch 批的 head 数（4 或 8，env 可调）
    uint32_t gq;        // 每 beam 查询 token 数（decode=1，验证=gamma）
    uint32_t chunks;    // query 分块数（每块最多 4 个 query，M=mChunk）
    uint32_t chunkQ;    // 每块 query 数
    uint32_t mChunk;    // 每块 cube M 行数（gq=1 用 kMP=16；否则 chunkQ*kRows）
    uint8_t cube[512];  // QK matmul 的 TCubeTiling blob
};

#endif  // GRP_ATTN_QK_TILING_H
