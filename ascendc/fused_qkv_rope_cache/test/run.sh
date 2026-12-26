#!/bin/bash
# Build and run the FusedQkRopeCache CPU-debug test.
#
# Compiles the actual Ascend C kernel (op_kernel/fused_qk_rope_cache.cpp) in
# ASCENDC_CPU_DEBUG mode against the tikicpulib runtime and executes it on the
# host x86 CPU (no NPU device required).
#
# Prerequisites: cmake (>=3.16), g++, a CANN toolkit with ccec/tikicpulib.
# The toolkit path below defaults to /usr/local/Ascend/cann.
set -e

INSTALL_PATH="${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/cann}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# cmake may be installed under ~/.local/bin (pip install cmake); make sure it is found.
export PATH="$HOME/.local/bin:$PATH"

cmake -S "$SCRIPT_DIR" -B "$SCRIPT_DIR/build" -DINSTALL_PATH="$INSTALL_PATH" -DCMAKE_BUILD_TYPE=Release
cmake --build "$SCRIPT_DIR/build" -j

export LD_LIBRARY_PATH="$INSTALL_PATH/lib64:$INSTALL_PATH/tools/tikicpulib/lib:$INSTALL_PATH/tools/tikicpulib/lib/Ascend910B1:$INSTALL_PATH/tools/simulator/Ascend910B1/lib:$LD_LIBRARY_PATH"

"$SCRIPT_DIR/build/fused_qk_rope_cache_cpu"
"$SCRIPT_DIR/build/fused_qk_rope_cache_cpu_bf16"