// BeamGrpTile：decode 组融合注意力的 packed 后缀 tile 构造（每步一次）。
#ifndef BEAM_GRP_TILE_TILING_H
#define BEAM_GRP_TILE_TILING_H
#include <cstdint>

struct BeamGrpTileTilingData {
    uint32_t n_groups;   // 组数 G
    uint32_t rows;       // batch 行数（含 beam 尾行）
    uint32_t bw;         // beam 宽度
    uint32_t bp;         // 共享 prompt 列宽
    uint32_t sm;         // 单 beam 后缀位块宽
    uint32_t bls;        // tile 列数 = bp + bw * sm
    uint32_t stride;     // req_to_token 行 stride（元素）
    uint32_t blocks;     // AIV 核数
    uint32_t gq;         // 每 beam 查询 token 数（decode=1，验证=gamma）
    uint32_t lensRows;   // lens 张量长度 = rows * gq
};

#endif  // BEAM_GRP_TILE_TILING_H
