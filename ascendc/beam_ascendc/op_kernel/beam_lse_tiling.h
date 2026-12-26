// BeamLse：逐行完整词表 logsumexp（beam 选优用）。
#ifndef BEAM_LSE_TILING_H
#define BEAM_LSE_TILING_H
#include <cstdint>

struct BeamLseTilingData {
    uint32_t rows;         // 行数（leader + tail）
    uint32_t vocab;        // 完整词表大小
    uint32_t blocks;       // 使用核数
    uint32_t isBf16;       // 1 = 输入 bf16（kernel 内 Cast 到 fp32 累加）
};

#endif  // BEAM_LSE_TILING_H
