#!/bin/bash
# 部署 beam 场景生产使用的全部自定义 AscendC 算子（先执行 build.sh）。
#
# 用法：
#   bash build.sh && bash deploy_all.sh
#   ASC_BUILD_DIR=/path/build_out bash deploy_all.sh
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
BUILD_OUT=${ASC_BUILD_DIR:-$HERE/build_out}

# op_dir:OpName（与 op_host/*.cpp OP_ADD 名称一致）
OPS=(
  "beam_grp_tile:BeamGrpTile"
  "beam_lse:BeamLse"
  "beam_lse_topk:BeamLseTopk"
  "fast_add_rms_norm:FastAddRmsNorm"
  "fast_swi_glu:FastSwiGlu"
  "grp_attn_asm:GrpAttnAsm"
  "grp_attn_pv:GrpAttnPv"
  "grp_attn_qk:GrpAttnQk"
  "grp_attn_qk_pv:GrpAttnQkPv"
  "kv_quant_static:KvQuantStatic"
  "lm_head_chunk_topk:LmHeadChunkTopk"
  "prefill_attn:PrefillAttn"
  "split_attn_qk_pv:SplitAttnQkPv"
  "split_qkv_norm_rope:SplitQkvNormRope"
  "split_qkv_norm_rope_kv:SplitQkvNormRopeKv"
)

for item in "${OPS[@]}"; do
  bash "$HERE/deploy_op.sh" "${item%%:*}" "${item##*:}" "$BUILD_OUT"
done
echo "DEPLOY_ALL_OK count=${#OPS[@]}"
