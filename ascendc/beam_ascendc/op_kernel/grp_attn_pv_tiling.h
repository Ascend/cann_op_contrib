#ifndef GRP_ATTN_PV_TILING_H
#define GRP_ATTN_PV_TILING_H
#include <cstdint>

struct GrpAttnPvTilingData {
    uint32_t groups;
    uint32_t bls;
    uint32_t tmpBytes;
    uint32_t wsPerBlock;   // 每 block 的 workspace 字节数
    uint32_t wsPerIter;    // 每组槽位的字节数
    uint32_t wsP;          // P 区相对槽基址的字节偏移（8 个 head × kMP × BLS bf16）
    uint32_t wsV;          // V tile 区相对槽基址的字节偏移
    uint32_t stage;        // 位掩码：1=gather 2=softmax 4=matmul（调试用）
    uint32_t smHeads;      // 每次 SoftMax 合并的 head 数（1/2/4）
    uint32_t maskFromGm;   // 1=从 mask 输入（每步预构建）读，0=内核内逐组建
    uint32_t mmBatch;      // 每次 IterateBatch 批的 head 数（4 或 8，env 可调）
    uint32_t gq;           // 每 beam 查询 token 数（decode=1，验证=gamma）
    uint32_t chunks;       // query 分块数
    uint32_t chunkQ;       // 每块 query 数
    uint32_t mChunk;       // 每块 cube M 行数
    float scale;
    uint8_t cubePv[512];
    // 按实际有效列宽 W=16,32,...,256 预计算的 SoftMaxTiling（每项 64B）：
    // kernel 每组建的 W=nEndPad 随组变化，若不匹配 tiling 会在 device 端每次
    // 调用重算 SoftMaxTilingFunc（1024 次/层）；查表后零重算。
    uint8_t smTilingByW[16][64];
};

struct GrpAttnAsmTilingData {
    uint32_t groups;       // 真实组数 G
    uint32_t bs;           // 空缺行哨兵行号（= G*4*gq）
    uint32_t gq;           // 每 beam 查询 token 数（decode=1，验证=gamma）
    uint32_t chunks;       // query 分块数
    uint32_t chunkQ;       // 每块 query 数
    uint32_t mChunk;       // 每块 O 的 M 行数
};

#endif  // GRP_ATTN_PV_TILING_H
