#ifndef ASCENDC_DYNAMIC_TILING_SYNC_COMPACT_TILING_EXAMPLE_H
#define ASCENDC_DYNAMIC_TILING_SYNC_COMPACT_TILING_EXAMPLE_H

#include <cstdint>

// Example of a compact dynamic tiling struct (596 B target instead of 2136 B).
// Keep only fields consumed by the kernel and use fixed-width types so the
// GET_TILING_DATA copy stays small.
struct CompactMixTiling {
  uint32_t num_blocks;
  uint32_t block_rows;
  uint32_t num_heads;
  uint32_t head_dim;
  uint32_t seq_len;
  uint32_t tile_rows;
  uint32_t flags;
  uint32_t reserved[2];
  float scale;
  float eps;
};

static_assert(sizeof(CompactMixTiling) <= 596, "keep dynamic tiling compact to limit GET_TILING_DATA cost");

#endif  // ASCENDC_DYNAMIC_TILING_SYNC_COMPACT_TILING_EXAMPLE_H
