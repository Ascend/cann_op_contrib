# Dynamic tiling load and MIX-kernel sync cost on Ascend910B3

## GET_TILING_DATA cost

On Ascend910B3 (CANN 9.2.1), a custom MIX kernel with a 2.1 KB dynamic tiling
struct pays ~10 us/layer to copy/initialize tiling at kernel entry:

- kernel entry early return without `GET_TILING_DATA`: 11.2 us/layer
- kernel with `GET_TILING_DATA` then early return: 21.5 us/layer
- generated code: AIV uses reserved UB + `copy_data_align64` (~1 us); AIC uses
  `copy_data_align64` reading GM word-by-word (~6 us for 596 B)

Shrinking the tiling struct from 2136 B to 596 B (and merging TBufs) reduced
QKPV from 67.2 to 60.9 us/layer (-9.4%) and PrefillAttn from 1.840 to 1.833
ms/28L.

## MIX-kernel synchronization cost

- `SyncAll<true>()` (AIV full-core barrier + PipeBarrier): ~15 us/layer
- CrossCore flag relay (flag8/9): ~2-4 us/layer
- Phase S tile redistribution saves ~0.75 us per 2-row tile, less than the
  SyncAll cost; per-block grouping + flag relay is faster.

## Recommendation

- Keep dynamic tiling structs compact (hundreds of bytes) and avoid unused
  fields; consider GM-pointer access mode for large tiling structs.
- Prefer CrossCore flag relay over `SyncAll<true>()` unless a full AIV barrier
  is strictly required; document both costs for MIX kernel authors.

E2E after tiling shrink: 291.13 QPS / mean 98.55 ms / P99 109.57 ms,
errors=0.
