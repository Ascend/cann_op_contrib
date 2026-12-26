#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="${ASCEND_KERNEL_BUILD_DIR:-$ROOT/build}"
OUT="$ROOT/output"
SOC="${SOC_VERSION:-${NPU_KERNEL_SOC_VERSION:-ascend910b1}}"
PYTHON="${PYTHON_EXECUTABLE:-$(command -v python3 || command -v python)}"
INSTALL=0

if [[ "${1:-}" == "--install" ]]; then
    INSTALL=1
elif [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    echo "Usage: [SOC_VERSION=ascend910b1] [PYTHON_EXECUTABLE=python3] ./build.sh [--install]"
    exit 0
elif [[ $# -gt 0 ]]; then
    echo "Unknown option: $1" >&2
    exit 2
fi

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    info=/etc/Ascend/ascend_cann_install.info
    toolkit=""
    if [[ -f "$info" ]]; then
        toolkit="$(awk -F= '/Toolkit_InstallPath/{print $2}' "$info")"
    fi
    if [[ -z "$toolkit" || ! -f "$toolkit/set_env.sh" ]]; then
        echo "CANN not found. Source set_env.sh or set ASCEND_HOME_PATH." >&2
        exit 1
    fi
    set +u
    source "$toolkit/set_env.sh"
    set -u
fi

command -v cmake >/dev/null
"$PYTHON" -c "import torch, torch_npu, setuptools, wheel"
ASCEND_INCLUDE_DIR="${ASCEND_INCLUDE_DIR:-${ASCEND_TOOLKIT_HOME:-$ASCEND_HOME_PATH}/$(arch)-linux/include}"
[[ -d "$ASCEND_INCLUDE_DIR" ]] || ASCEND_INCLUDE_DIR="$ASCEND_HOME_PATH/include"
rm -rf "$BUILD" "$OUT"
mkdir -p "$BUILD" "$OUT"

cmake -S "$ROOT" -B "$BUILD" \
    -DASCEND_HOME_PATH="$ASCEND_HOME_PATH" \
    -DASCEND_INCLUDE_DIR="$ASCEND_INCLUDE_DIR" \
    -DSOC_VERSION="$SOC" \
    -DPYTHON_EXECUTABLE="$PYTHON"
cmake --build "$BUILD" -j "${JOBS:-$(nproc)}"

(
    cd "$ROOT/python/fused_qk_rope_cache_ascendc"
    rm -rf build dist *.egg-info
    "$PYTHON" setup.py bdist_wheel
    mv dist/*.whl "$OUT/"
)

wheel=("$OUT"/*.whl)
echo "Built ${wheel[0]}"
if [[ "$INSTALL" == 1 ]]; then
    "$PYTHON" -m pip install --force-reinstall --no-deps "${wheel[0]}"
fi
