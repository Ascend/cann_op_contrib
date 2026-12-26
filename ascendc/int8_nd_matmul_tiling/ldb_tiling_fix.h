#ifndef ASCENDC_INT8_ND_MATMUL_TILING_LDB_FIX_H
#define ASCENDC_INT8_ND_MATMUL_TILING_LDB_FIX_H

#include <cstdint>

namespace ascendc_example {

struct Int8NdMatmulShape {
  uint32_t m;
  uint32_t k;
  uint32_t n;
  uint32_t ldb;  // row stride of B[K, N] in elements
};

// Validate the ND B row stride before running MatmulApiTiling::GetTiling.
// GetTiling derives Kb from K only and loses ldb for int8 ND inputs; callers
// must set Kb from ldb so B rows are addressed with the real stride.
inline bool ValidateInt8NdMatmulShape(const Int8NdMatmulShape& shape, const char** err) {
  if (shape.m == 0 || shape.k == 0 || shape.n == 0) {
    *err = "int8 ND matmul: M/K/N must be non-zero";
    return false;
  }
  if (shape.ldb < shape.n) {
    *err = "int8 ND matmul: ldb must be >= N";
    return false;
  }
  return true;
}

// Host-side workaround until GetTiling propagates ldb itself.
// tiling.SetKb(shape.ldb) after MatmulApiTiling::GetTiling(...).
inline uint32_t ResolveInt8NdKb(const Int8NdMatmulShape& shape) {
  return shape.ldb;
}

}  // namespace ascendc_example

#endif  // ASCENDC_INT8_ND_MATMUL_TILING_LDB_FIX_H
