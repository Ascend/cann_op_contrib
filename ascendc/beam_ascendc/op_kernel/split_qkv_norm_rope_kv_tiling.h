// SplitQkvNormRope tiling：QKV 切分 + Q/K RMSNorm + RoPE（NeoX half）+ V 直写。
// 输入 qkv [rows, 4096] bf16，输出 q [rows, 2048] / k [rows, 1024] / v [rows, 1024] bf16。
#ifndef SPLIT_QKV_NORM_ROPE_KV_TILING_H
#define SPLIT_QKV_NORM_ROPE_KV_TILING_H

#include <cstdint>

struct SplitQkvNormRopeKvTilingData {
    uint32_t rows;
    uint32_t blocks;
};

#endif
