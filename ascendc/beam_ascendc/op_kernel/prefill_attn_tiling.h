// PrefillAttn 的 host/kernel 共享 tiling。
#ifndef PREFILL_ATTN_TILING_H
#define PREFILL_ATTN_TILING_H
#include <cstdint>

struct PrefillAttnTilingData {
    uint32_t groups;      // cu 张量槽位数（固定 40，每 block 最多 2 个任务）
    uint32_t blocks;      // 使用核数（20）
    uint32_t stage;       // 位掩码调试：1=QK 2=softmax 4=PV
    uint32_t smRows;      // 每次 SoftMax 处理的行数（16/32/64，整除 128）
    uint32_t tmpBytes;    // SoftMax sharedTmpBuffer 字节数
    uint32_t wsP;         // P 区相对槽基址的字节偏移
    uint32_t wsPerSlot;   // 单槽字节数（S + P）
    uint32_t wsPerBlock;  // 每 block 字节数（2 槽）
    float scale;
    uint8_t cubeQk[256];  // QK matmul 的 TCubeTiling blob
    uint8_t cubePv[256];  // PV matmul 的 TCubeTiling blob
    uint8_t smTiling[64]; // 宽度 128、行数 smRows 的 SoftMaxTiling
};

#endif  // PREFILL_ATTN_TILING_H
