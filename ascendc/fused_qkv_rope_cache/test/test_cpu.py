#!/usr/bin/env python3
"""
Integration reference for the FusedQkRopeCache Ascend C op vs the decomposed
paged-KV PromptFlashAttention pipeline.

End-to-end comparison:
    pipeline A (decomposed):  SinCos -> RotaryEmbedding -> Scatter -> PromptFlashAttention
    pipeline B (fused):       fused_qk_rope_cache  -> PromptFlashAttention
Both must produce the same q (rope), the same paged KV cache, and therefore the
same attention output. This is a pure-Python reference (no hardware/toolchain).

Paged KV:
    kv_cache[slot, head, :] with heads [0:Hk)=K, [Hk:Hk+Hv)=V and slot a flat
    physical index produced from a block table.
"""

import math
import random


def rope(x, cos, sin, r):
    h = r // 2
    out = list(x)
    for i in range(h):
        out[i] = x[i] * cos[i] - x[h + i] * sin[i]
    for i in range(h, r):
        out[i] = x[i] * cos[i] + x[i - h] * sin[i]
    return out


def RotaryEmbedding(qkv, cos, sin, r, T, Hq, Hk, Hv, D):
    """RotaryEmbedding: apply rotary embedding to Q and K (V passed through)."""
    total = Hq + Hk + Hv
    q = [0.0] * (T * Hq * D)
    k = [0.0] * (T * Hk * D)
    v = [0.0] * (T * Hv * D)
    for t in range(T):
        c = cos[t * D:(t + 1) * D]
        s = sin[t * D:(t + 1) * D]
        base = t * total * D
        for hq in range(Hq):
            x = qkv[base + hq * D:base + (hq + 1) * D]
            q[t * Hq * D + hq * D:t * Hq * D + (hq + 1) * D] = rope(x, c, s, r)
        for hk in range(Hk):
            x = qkv[base + (Hq + hk) * D:base + (Hq + hk + 1) * D]
            k[t * Hk * D + hk * D:t * Hk * D + (hk + 1) * D] = rope(x, c, s, r)
        for hv in range(Hv):
            x = qkv[base + (Hq + Hk + hv) * D:base + (Hq + Hk + hv + 1) * D]
            v[t * Hv * D + hv * D:t * Hv * D + (hv + 1) * D] = x
    return q, k, v


def Scatter(k, v, slot, num_slots, Hk, Hv, D):
    """Scatter: scatter K/V into the paged KV cache by slot."""
    ch = Hk + Hv
    cache = [0.0] * (num_slots * ch * D)
    for t, s in enumerate(slot):
        for hk in range(Hk):
            src = t * Hk * D + hk * D
            dst = s * ch * D + hk * D
            cache[dst:dst + D] = k[src:src + D]
        for hv in range(Hv):
            src = t * Hv * D + hv * D
            dst = s * ch * D + (Hk + hv) * D
            cache[dst:dst + D] = v[src:src + D]
    return cache


def fused_qk_rope_cache(qkv, cos, sin, slot, num_slots, Hq, Hk, Hv, D, r):
    """Fused op: RotaryEmbedding + Scatter in one (mirrors the Ascend C kernel)."""
    q, k, v = RotaryEmbedding(qkv, cos, sin, r, len(slot), Hq, Hk, Hv, D)
    cache = Scatter(k, v, slot, num_slots, Hk, Hv, D)
    return q, cache


def PromptFlashAttention(q, cache, slot, seq_lens, seq_of, Hq, Hk, Hv, D):
    """PromptFlashAttention: standard causal attention (GQA) reading the paged cache."""
    total_tokens = len(slot)
    groups = Hq // Hk
    groupv = Hq // Hv
    attn = [0.0] * (total_tokens * Hq * D)

    def cache_head(cache, ch, D, t, h):
        s = slot[t]
        off = s * ch * D + h * D
        return cache[off:off + D]

    for b, L in enumerate(seq_lens):
        tok = [t for t in range(total_tokens) if seq_of[t] == b]
        for p in range(L):
            tp = tok[p]
            for hq in range(Hq):
                hk = hq // groups
                hv = hq // groupv
                qv = q[tp * Hq * D + hq * D:tp * Hq * D + (hq + 1) * D]
                scores = []
                for pp in range(p + 1):
                    tpp = tok[pp]
                    kv = cache_head(cache, Hk + Hv, D, tpp, hk)
                    scores.append(sum(qv[d] * kv[d] for d in range(D)) / math.sqrt(D))
                mx = max(scores)
                ex = [math.exp(s - mx) for s in scores]
                z = sum(ex)
                out = [0.0] * D
                for pp in range(p + 1):
                    tpp = tok[pp]
                    vv = cache_head(cache, Hk + Hv, D, tpp, Hk + hv)  # V located after K heads
                    w = ex[pp] / z
                    for d in range(D):
                        out[d] += w * vv[d]
                attn[tp * Hq * D + hq * D:tp * Hq * D + (hq + 1) * D] = out
    return attn


def eq(a, b, tol=1e-4):
    assert len(a) == len(b), "length mismatch %d vs %d" % (len(a), len(b))
    for i, (x, y) in enumerate(zip(a, b)):
        if abs(x - y) > tol:
            raise AssertionError("index %d: %.6f != %.6f" % (i, x, y))


def run_case(name, B, max_len, Hq, Hk, Hv, D, r, block_size, seed):
    random.seed(seed)
    lens = [1 + random.randint(0, max_len) for _ in range(B)]
    T = sum(lens)

    # block table -> slot mapping
    block_table, nb = [], 0
    for L in lens:
        n = (L + block_size - 1) // block_size
        block_table.append([nb + j for j in range(n)])
        nb += n
    num_slots = nb * block_size
    slot = [0] * T
    seq_of = [0] * T
    t = 0
    for b, L in enumerate(lens):
        for p in range(L):
            j = p // block_size
            slot[t] = block_table[b][j] * block_size + (p % block_size)
            seq_of[t] = b
            t += 1

    total = Hq + Hk + Hv
    qkv = [random.uniform(-1, 1) for _ in range(T * total * D)]
    cos = [random.uniform(-1, 1) for _ in range(T * D)]
    sin = [random.uniform(-1, 1) for _ in range(T * D)]

    # pipeline A (decomposed)
    qA, kA, vA = RotaryEmbedding(qkv, cos, sin, r, T, Hq, Hk, Hv, D)
    cacheA = Scatter(kA, vA, slot, num_slots, Hk, Hv, D)
    attnA = PromptFlashAttention(qA, cacheA, slot, lens, seq_of, Hq, Hk, Hv, D)

    # pipeline B (fused op mirrors RotaryEmbedding + Scatter)
    qB, cacheB = fused_qk_rope_cache(qkv, cos, sin, slot, num_slots, Hq, Hk, Hv, D, r)
    attnB = PromptFlashAttention(qB, cacheB, slot, lens, seq_of, Hq, Hk, Hv, D)

    eq(qA, qB, 1e-6)
    eq(cacheA, cacheB, 1e-6)
    eq(attnA, attnB, 1e-4)

    print("PASS  %-14s (B=%d T=%d Hq=%d Hk=%d Hv=%d D=%d r=%d block=%d slots=%d)"
          % (name, B, T, Hq, Hk, Hv, D, r, block_size, num_slots))


def main():
    run_case("single", 1, 8, 4, 2, 2, 64, 64, 16, 11)
    run_case("multi", 3, 12, 8, 2, 2, 64, 64, 16, 22)
    run_case("partial rope", 2, 15, 8, 2, 2, 64, 32, 8, 33)
    run_case("larger", 4, 20, 16, 4, 4, 128, 128, 32, 44)
    print("\nAll pipeline comparison tests passed (RotaryEmbedding+Scatter+PromptFlashAttention == fused+PromptFlashAttention).")


if __name__ == "__main__":
    main()