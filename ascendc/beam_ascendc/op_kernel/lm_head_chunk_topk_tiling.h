// LmHeadChunkTopk：lm_head 分块 GEMM 的流式 epilogue（逐行 LSE + top-k 状态更新）。
#ifndef LM_HEAD_CHUNK_TOPK_TILING_H
#define LM_HEAD_CHUNK_TOPK_TILING_H
#include <cstdint>

struct LmHeadChunkTopkTilingData {
    uint32_t rows;      // 行数（leader + tail）
    uint32_t chunk;     // 本块词表宽度（logits_chunk 列数）
    uint32_t vocabOff;  // 本块在完整词表中的起始 token 下标
    uint32_t k;         // top-k（<= 8）
    uint32_t isFirst;   // 1 = 首块（初始化状态，不读 state）
    uint32_t isLast;    // 1 = 末块（写 out_lp/out_idx）
    uint32_t blocks;    // 使用核数
};

#endif  // LM_HEAD_CHUNK_TOPK_TILING_H
