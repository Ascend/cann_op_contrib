// FastAddRmsNorm 的 host/kernel 共享 tiling。
#ifndef FAST_ADD_RMS_NORM_TILING_H
#define FAST_ADD_RMS_NORM_TILING_H
#include <cstdint>

struct FastAddRmsNormTilingData {
    uint32_t rows;     // 行数
    uint32_t blocks;   // AIV 核数
};

#endif  // FAST_ADD_RMS_NORM_TILING_H
