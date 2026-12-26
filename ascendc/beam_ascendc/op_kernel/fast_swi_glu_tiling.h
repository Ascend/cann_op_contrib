// FastSwiGlu 的 host/kernel 共享 tiling。
#ifndef FAST_SWIGLU_TILING_H
#define FAST_SWIGLU_TILING_H
#include <cstdint>

struct FastSwiGluTilingData {
    uint32_t rows;     // 行数
    uint32_t blocks;   // AIV 核数
};

#endif  // FAST_SWIGLU_TILING_H
