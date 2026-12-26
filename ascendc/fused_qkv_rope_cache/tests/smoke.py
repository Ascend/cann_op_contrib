"""NPU smoke test for the fused QKV prologue op.

Checks, for float16 and bfloat16:
  * split + per-head q/k RMSNorm + rotate-half RoPE + K/V scatter
    against the decomposed torch reference,
  * NPUGraph capture/replay produces the same result (the S3 replay path
    captures this op inside the engine graph).
"""

import torch
import torch_npu

import fused_qk_rope_cache_ascendc  # noqa: F401  (loads libfused_qk_rope_cache_ascendc.so)

Hq, Hk, D = 16, 8, 128
EPS = 1e-6


def reference(qkv, gq, gk, cos, sin, slot, num_slots, dtype):
    tokens = qkv.shape[0]
    q = qkv[:, :Hq].reshape(tokens, Hq, D).float()
    k = qkv[:, Hq : Hq + Hk].reshape(tokens, Hk, D).float()
    v = qkv[:, Hq + Hk :].reshape(tokens, Hk, D)

    def rms(x, gamma):
        rstd = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
        return x * rstd * gamma.float()

    def rope(x):
        half = D // 2
        c = cos.float().unsqueeze(1)
        s = sin.float().unsqueeze(1)
        rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
        return x * c + rot * s

    q = rope(rms(q, gq)).to(dtype)
    k = rope(rms(k, gk)).to(dtype)
    k_cache = torch.zeros(num_slots, Hk, D, dtype=dtype, device=qkv.device)
    v_cache = torch.zeros(num_slots, Hk, D, dtype=dtype, device=qkv.device)
    k_cache[slot.long()] = k
    v_cache[slot.long()] = v
    return q, k_cache, v_cache


def run_case(dtype, T):
    torch.manual_seed(7)
    qkv = torch.randn(T, Hq + 2 * Hk, D, dtype=dtype, device="npu:0")
    gq = torch.rand(D, dtype=dtype, device="npu:0") + 0.5
    gk = torch.rand(D, dtype=dtype, device="npu:0") + 0.5
    cos = torch.randn(T, D, dtype=dtype, device="npu:0")
    sin = torch.randn(T, D, dtype=dtype, device="npu:0")
    slot = torch.randperm(T, dtype=torch.int32, device="npu:0")
    num_slots = T

    q_out = torch.empty(T, Hq, D, dtype=dtype, device="npu:0")
    k_cache = torch.zeros(num_slots, Hk, D, dtype=dtype, device="npu:0")
    v_cache = torch.zeros(num_slots, Hk, D, dtype=dtype, device="npu:0")

    torch.ops.npu.fused_qk_rope_cache(
        qkv, gq, gk, cos, sin, slot, q_out, k_cache, v_cache, EPS
    )
    torch.npu.synchronize()

    eq, ek, ev = reference(qkv, gq, gk, cos, sin, slot, num_slots, dtype)
    tol = 2e-2 if dtype == torch.float16 else 1e-1
    torch.testing.assert_close(q_out, eq, rtol=tol, atol=tol)
    torch.testing.assert_close(k_cache, ek, rtol=tol, atol=tol)
    torch.testing.assert_close(v_cache, ev, rtol=0, atol=0)

    # graph capture / replay (engine S3 path)
    q2 = torch.empty_like(q_out)
    k2 = torch.zeros_like(k_cache)
    v2 = torch.zeros_like(v_cache)
    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        torch.ops.npu.fused_qk_rope_cache(
            qkv, gq, gk, cos, sin, slot, q2, k2, v2, EPS
        )  # warmup outside capture
        torch.npu.synchronize()
        with torch.npu.graph(graph):
            torch.ops.npu.fused_qk_rope_cache(
                qkv, gq, gk, cos, sin, slot, q2, k2, v2, EPS
            )
        torch.npu.synchronize()
        q2.zero_()
        k2.zero_()
        v2.zero_()
        graph.replay()
        torch.npu.synchronize()
    torch.testing.assert_close(q2, eq, rtol=tol, atol=tol)
    torch.testing.assert_close(k2, ek, rtol=tol, atol=tol)
    torch.testing.assert_close(v2, ev, rtol=0, atol=0)
    print(f"PASS {str(dtype):15s} (graph capture + numeric)")


if __name__ == "__main__":
    for tokens in (64, 832):  # 1-2 tokens/core and the multi-token pipeline
        run_case(torch.float16, tokens)
        run_case(torch.bfloat16, tokens)
    print("fused_qk_rope_cache smoke test passed")
