// BeamLseTopk：逐行完整词表 logsumexp + top-k（beam 选优用）。
#ifndef BEAM_LSE_TOPK_TILING_H
#define BEAM_LSE_TOPK_TILING_H
#include <cstdint>

struct BeamLseTopkTilingData {
    uint32_t rows;    // 行数（leader + tail）
    uint32_t vocab;   // 完整词表大小
    uint32_t k;       // top-k（<= 8）
    uint32_t blocks;  // 使用核数
    uint32_t isBf16;  // 输入 logits 为 bf16 时置 1（kernel 内按块 Cast 到 fp32）
    uint32_t skip1b;  // 诊断：1 = 跳过 pass1b（top-k 提取），只测 pass1/lse 开销
};

#endif  // BEAM_LSE_TOPK_TILING_H
