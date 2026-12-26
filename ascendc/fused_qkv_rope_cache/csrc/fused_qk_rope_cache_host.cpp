// Licensed under the BSD 3-Clause License.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include <ATen/ATen.h>
#include <torch/library.h>

#include "aclrtlaunch_fused_qk_rope_cache.h"
#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace {

// Fused attention prologue for the static (S3) replay path:
//   split packed QKV -> per-head q/k RMSNorm -> rotate-half RoPE
//   -> Q out (contiguous) + K/V scatter into slot-indexed BSND caches.
at::Tensor fused_qk_rope_cache(const at::Tensor &qkv, const at::Tensor &qGamma,
                               const at::Tensor &kGamma, const at::Tensor &cos,
                               const at::Tensor &sin, const at::Tensor &slot,
                               at::Tensor qOut, at::Tensor kCache,
                               at::Tensor vCache, double eps)
{
    TORCH_CHECK(qkv.device().type() == c10::DeviceType::PrivateUse1,
                "fused_qk_rope_cache: qkv must be on NPU");
    TORCH_CHECK(qkv.dim() == 3,
                "fused_qk_rope_cache: qkv must be [T, Hq + 2*Hk, D]");
    const int64_t tokens = qkv.size(0);
    const int64_t totalHeads = qkv.size(1);
    const int64_t headDim = qkv.size(2);
    TORCH_CHECK(headDim == 128,
                "fused_qk_rope_cache: only head_dim == 128 is supported");
    TORCH_CHECK(tokens > 0, "fused_qk_rope_cache: empty token batch");
    TORCH_CHECK(totalHeads > 0 && totalHeads <= 32,
                "fused_qk_rope_cache: total heads out of range");
    TORCH_CHECK(qkv.scalar_type() == at::kHalf ||
                    qkv.scalar_type() == at::kBFloat16,
                "fused_qk_rope_cache: qkv must be float16 or bfloat16");
    TORCH_CHECK(qGamma.scalar_type() == qkv.scalar_type() &&
                    kGamma.scalar_type() == qkv.scalar_type() &&
                    cos.scalar_type() == qkv.scalar_type() &&
                    sin.scalar_type() == qkv.scalar_type() &&
                    qOut.scalar_type() == qkv.scalar_type() &&
                    kCache.scalar_type() == qkv.scalar_type() &&
                    vCache.scalar_type() == qkv.scalar_type(),
                "fused_qk_rope_cache: all tensors must share the qkv dtype");
    TORCH_CHECK(qGamma.numel() == headDim && kGamma.numel() == headDim,
                "fused_qk_rope_cache: q/k gamma must be [head_dim]");
    TORCH_CHECK(cos.dim() == 2 && cos.size(0) == tokens && cos.size(1) == headDim &&
                    sin.dim() == 2 && sin.size(0) == tokens && sin.size(1) == headDim,
                "fused_qk_rope_cache: cos/sin must be [T, head_dim]");
    TORCH_CHECK(slot.scalar_type() == at::kInt && slot.numel() == tokens,
                "fused_qk_rope_cache: slot must be int32 [T]");
    TORCH_CHECK(qOut.dim() == 3 && qOut.size(0) == tokens &&
                    qOut.size(2) == headDim,
                "fused_qk_rope_cache: qOut must be [T, Hq, D]");
    const int64_t hq = qOut.size(1);
    // K/V caches are BSND: either [bs, cache_len, Hk, D] (engine static KV)
    // or the equivalent flat [bs*cache_len, Hk, D]; slot indexes the flat axis.
    int64_t hk = 0;
    if (kCache.dim() == 4) {
        TORCH_CHECK(kCache.size(3) == headDim,
                    "fused_qk_rope_cache: kCache last dim != head_dim");
        hk = kCache.size(2);
        TORCH_CHECK(vCache.sizes() == kCache.sizes(),
                    "fused_qk_rope_cache: kCache/vCache shapes differ");
        TORCH_CHECK(qOut.size(0) == tokens,
                    "fused_qk_rope_cache: qOut tokens mismatch");
    } else {
        TORCH_CHECK(kCache.dim() == 3 && kCache.size(2) == headDim &&
                        vCache.sizes() == kCache.sizes(),
                    "fused_qk_rope_cache: kCache/vCache must be [slots, Hk, D] "
                    "or [bs, len, Hk, D]");
        hk = kCache.size(1);
    }
    TORCH_CHECK(hq > 0 && hk > 0 && totalHeads == hq + 2 * hk,
                "fused_qk_rope_cache: qkv heads != Hq + 2*Hk");
    TORCH_CHECK(qkv.is_contiguous() && qGamma.is_contiguous() &&
                    kGamma.is_contiguous() && cos.is_contiguous() &&
                    sin.is_contiguous() && slot.is_contiguous() &&
                    qOut.is_contiguous() && kCache.is_contiguous() &&
                    vCache.is_contiguous(),
                "fused_qk_rope_cache: inputs/outputs must be contiguous");
    TORCH_CHECK(std::isfinite(eps) && eps > 0.0,
                "fused_qk_rope_cache: eps must be finite and positive");

    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    const int64_t coreNum = static_cast<int64_t>(platform->GetCoreNumAiv());
    TORCH_CHECK(coreNum > 0,
                "fused_qk_rope_cache: cannot query Vector Core count");
    const uint32_t blockDim = static_cast<uint32_t>(
        std::min<int64_t>(coreNum, tokens));
    const int64_t dtypeCode =
        (qkv.scalar_type() == at::kHalf) ? 0 : 1;
    const float epsF = static_cast<float>(eps);

    void *qkvPtr = const_cast<void *>(qkv.data_ptr());
    void *qgPtr = const_cast<void *>(qGamma.data_ptr());
    void *kgPtr = const_cast<void *>(kGamma.data_ptr());
    void *cosPtr = const_cast<void *>(cos.data_ptr());
    void *sinPtr = const_cast<void *>(sin.data_ptr());
    void *slotPtr = const_cast<void *>(slot.data_ptr());
    void *qOutPtr = qOut.data_ptr();
    void *kCachePtr = kCache.data_ptr();
    void *vCachePtr = vCache.data_ptr();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto launch = [=]() -> int {
        ACLRT_LAUNCH_KERNEL(fused_qk_rope_cache)(
            blockDim, stream, qkvPtr, qgPtr, kgPtr, cosPtr, sinPtr, slotPtr,
            qOutPtr, kCachePtr, vCachePtr, tokens, hq, hk, epsF, dtypeCode);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("fused_qk_rope_cache", launch);
    return qOut;
}

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("fused_qk_rope_cache(Tensor qkv, Tensor q_gamma, Tensor k_gamma, "
          "Tensor cos, Tensor sin, Tensor slot, Tensor(a!) q_out, "
          "Tensor(b!) k_cache, Tensor(c!) v_cache, float eps) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("fused_qk_rope_cache", TORCH_FN(fused_qk_rope_cache));
}

}  // namespace
