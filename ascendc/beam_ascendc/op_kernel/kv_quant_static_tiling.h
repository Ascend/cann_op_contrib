// KvQuantStatic 的 host/kernel 共享 tiling。
#ifndef KV_QUANT_STATIC_TILING_H
#define KV_QUANT_STATIC_TILING_H
#include <cstdint>

struct KvQuantStaticTilingData {
    uint32_t layers;      // 层数（2D 单层调用 = 1）
    uint32_t cap;         // k_tmp 每层行容量（2D 调用 = rows）
    uint32_t rows;        // 本次待量化 token 行数（每层）
    uint32_t cacheSlots;  // int8 cache 每层槽位数
    uint32_t invStride;   // k_inv/v_inv 的层步长（1D 共享表 = 0）
    uint32_t slotI64;     // slots dtype：1 = int64，0 = int32
};

#endif  // KV_QUANT_STATIC_TILING_H
