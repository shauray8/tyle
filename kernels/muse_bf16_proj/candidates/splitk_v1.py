# okc: problem=muse_bf16_proj
"""Skinny projections as one Triton launch each: swap-AB split-K with an in-kernel reduction.

out[m, n] = x[m, k] @ W[n, k]^T. Decode/verify m is tiny, so the weight tile is the MMA's M side
(acc[BN, BM] = W[BN, BK] @ x[BM, BK]^T) and K is split over ~4 CTAs per SM to keep enough bytes in
flight from a cold L2. Each split writes an FP32 partial; a per-tile counter picks the last CTA to
finish, which sums the partials, writes the output and resets the counter (no memset, no cast kernel).
The FP32 router is split in-kernel into BF16 hi + lo with FP32 accumulation (allowed at any m).
Above MAX_BM tokens: cuBLAS (BF16 layers) or SGLang's hi/lo GEMMs (router), for now.
"""

from typing import TypedDict

import torch
import triton
import triton.language as tl


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


TARGET_CTAS = 4 * 132
WS_FLOATS = 8 << 20   # FP32 partials workspace (32 MiB)
MAX_TILES = 1024      # counters, one per output tile
MAX_BM = 64


@triton.jit
def _skinny_splitk(x_ptr, w_ptr, out_ptr, ws_ptr, cnt_ptr, M,
                   stride_xm, stride_wn, stride_om,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   SPLIT: tl.constexpr, K_PER_SPLIT: tl.constexpr, STAGES: tl.constexpr,
                   W_FP32: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m = tl.arange(0, BM)
    m_mask = offs_m < M
    k0 = pid_k * K_PER_SPLIT
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for kk in tl.range(0, K_PER_SPLIT, BK, num_stages=STAGES):
        offs_k = k0 + kk + tl.arange(0, BK)
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :], eviction_policy="evict_first")
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :], mask=m_mask[:, None], other=0.0)
        if W_FP32:
            hi = w.to(tl.bfloat16)
            lo = (w - hi.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(hi, tl.trans(x), acc)
            acc = tl.dot(lo, tl.trans(x), acc)
        else:
            acc = tl.dot(w, tl.trans(x), acc)

    out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
    if SPLIT == 1:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask[None, :])
    else:
        tile = BN * BM
        ws_tile = ws_ptr + pid_n * SPLIT * tile + tl.arange(0, BN)[:, None] * BM + offs_m[None, :]
        tl.store(ws_tile + pid_k * tile, acc, mask=m_mask[None, :], cache_modifier=".cg")
        tl.debug_barrier()
        done = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
        if done == SPLIT - 1:
            total = tl.zeros((BN, BM), dtype=tl.float32)
            for s in range(SPLIT):
                total += tl.load(ws_tile + s * tile, mask=m_mask[None, :], other=0.0, cache_modifier=".cg")
            tl.store(out_ptrs, total.to(out_ptr.dtype.element_ty), mask=m_mask[None, :])
            tl.atomic_xchg(cnt_ptr + pid_n, 0, sem="relaxed", scope="gpu")


def _plan(m, n, k, w_fp32):
    bm = max(16, triton.next_power_of_2(m))
    bn = 64
    bk = 64 if w_fp32 else 128
    tiles = n // bn
    # FP32 partials (written + read, m rows each) stay under ~1/8 of the weight bytes.
    max_split = max(1, (k * (4 if w_fp32 else 2)) // (64 * m))
    split = 1
    while tiles * split * 2 <= TARGET_CTAS and k // (split * 2) >= bk and split * 2 <= max_split:
        split *= 2
    stages = max(2, min(4, (k // split) // bk))
    return bm, bn, bk, split, stages


def prepare(weights):
    dev = weights["qkv_gate"].device
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    return {
        **{name: w.contiguous() for name, w in weights.items()},
        "router_hi_t": hi.t().contiguous(),
        "router_lo_t": lo.t().contiguous(),
        "ws": torch.empty(WS_FLOATS, dtype=torch.float32, device=dev),
        "cnt": torch.zeros(MAX_TILES, dtype=torch.int32, device=dev),
    }


def kernel_fn(data, state):
    cfg = data["config"]
    x, layer, m, n, k = data["x"], cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    w = state[layer]
    w_fp32 = w.dtype == torch.float32
    if m > MAX_BM:
        if w_fp32:  # SGLang's path above 8 tokens: two BF16 GEMMs on the hi/lo split, FP32 accumulation
            acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
            acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
            return acc
        return x @ w[:n].T  # cuBLAS, as SGLang
    bm, bn, bk, split, stages = _plan(m, n, k, w_fp32)
    assert n % bn == 0 and k % (bk * split) == 0 and n // bn <= MAX_TILES and n * bm * split <= WS_FLOATS
    out = torch.empty((m, n), dtype=torch.float32 if w_fp32 else torch.bfloat16, device=x.device)
    _skinny_splitk[(n // bn, split)](
        x, w, out, state["ws"], state["cnt"], m,
        x.stride(0), w.stride(0), out.stride(0),
        BM=bm, BN=bn, BK=bk, SPLIT=split, K_PER_SPLIT=k // split, STAGES=stages,
        W_FP32=w_fp32, num_warps=4)
    return out
