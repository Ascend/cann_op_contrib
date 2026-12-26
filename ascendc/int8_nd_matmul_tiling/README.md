# int8 ND matmul tiling: propagate B row stride (ldb) into Kb

## Problem

For an int8 ND matmul in a MIX kernel (A `[M, K]` int8, B `[K, N]` int8 with
row stride `ldb=1024`), `MatmulApiTiling::GetTiling` classified `Kb` as
`K=128` and dropped the ND B row stride. As a result the output `S` only had
column 0 correct. Calling `cube.set_Kb(ldb)` on the host restored the row
stride and made `S` bit-identical to the simulation.

## Fix

- Read B's ND row stride (`ldb`) when computing int8 ND matmul tiling and set
  `Kb` from it (see `ldb_tiling_fix.h`).
- Validate `ldb >= N` and emit an explicit error log instead of silently
  producing wrong columns.
- Add a correctness test comparing the kernel output with the reference for
  `N > 128` (e.g. `ldb=1024`).

## Measurements (Ascend910B3, CANN 9.2.1)

- int8 QK cube: 202.7 us vs fp16 cube 204.7 us; `nEnd` 288/96/192 all ~146 us
  (fixed ~1.4 us per `IterateAll` dominates; 2048 calls / 20 AIC = 102/AIC).
- Accuracy: int8 QK rel_err 1.49% vs fp16 baseline 0.17%, so production keeps
  the fp16 cube path for now.
