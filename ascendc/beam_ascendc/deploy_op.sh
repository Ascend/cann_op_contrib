#!/bin/bash
# 部署单个自定义 AscendC 算子到 CANN customize vendor 目录。
#
# 用法：
#   bash deploy_op.sh <op_dir> <OpName> [build_out]
#   ASC_BUILD_DIR=/path/build_out ASCEND_CUSTOMIZE_DIR=/path/customize bash deploy_op.sh ...
#
# 产物来自 build.sh 的 build_out：op_kernel/ascendc_kernels/binary 下按
# op_dir 归档的 .o/.json 与 config，以及 op_host 生成的 tiling/proto/api so。
set -e
D=$1   # e.g. fast_add_rms_norm
P=$2   # e.g. FastAddRmsNorm
HERE=$(cd "$(dirname "$0")" && pwd)
B=${3:-${ASC_BUILD_DIR:-$HERE/build_out}}
I=${ASCEND_CUSTOMIZE_DIR:-/usr/local/Ascend/cann-9.2.1/opp/vendors/customize}
K=$I/op_impl/ai_core/tbe/kernel

mkdir -p "$K/ascend910b/$D" "$K/config/ascend910b"
rm -f "$K/ascend910b/$D/${P}_"*.o "$K/ascend910b/$D/${P}_"*.json
cp "$B/op_kernel/ascendc_kernels/binary/ascend910b/$D/${P}_"*.o "$K/ascend910b/$D/"
cp "$B/op_kernel/ascendc_kernels/binary/ascend910b/$D/${P}_"*.json "$K/ascend910b/$D/"
cp "$B/op_kernel/ascendc_kernels/binary/config/ascend910b/$D.json" "$K/config/ascend910b/$D.json"
cp "$B/op_kernel/ascendc_kernels/binary/config/ascend910b/binary_info_config.json" "$K/config/ascend910b/binary_info_config.json"
if [ -f "$B/op_host/libcust_opmaster_rt2.0.so" ]; then
  cp "$B/op_host/libcust_opmaster_rt2.0.so" "$I/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so"
fi
if [ -f "$B/op_host/libcust_opapi.so" ]; then
  cp "$B/op_host/libcust_opapi.so" "$I/op_api/lib/libcust_opapi.so"
fi
if [ -f "$B/op_host/libcust_opsproto_rt2.0.so" ]; then
  cp "$B/op_host/libcust_opsproto_rt2.0.so" "$I/op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so"
fi
echo "DEPLOY_OK $D $P"
