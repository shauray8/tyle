# okc: problem=muse_bf16_proj
"""Skinny projections as one Triton launch each: swap-AB split-K, vectorized in-kernel reduction.

out[m, n] = x[m, k] @ W[n, k]^T. The weight tile is the MMA's M side (acc[BN, BM] = W[BN, BK] @
x[BM, BK]^T) so m = 1..64 costs one MMA column block. Parallelism comes from narrow N tiles first and a
small power-of-two K split second. Each split writes an FP32 partial; a per-tile counter picks the last
CTA, which loads all partials in one [SPLIT, BN, BM] block, sums them, stores the output and resets the
counter (single launch: no memset, no cast kernel). The FP32 router runs as an in-kernel BF16 hi + lo
pair with FP32 accumulation. Weight tiles load either with plain LDGs or as TMA blocks through a host
TensorDescriptor (cfg[5]); configs per (layer, m) come from harness/tune_bf16.py on the H200.
"""

from typing import TypedDict

import torch
import triton
import triton.language as tl
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
from triton.tools.tensor_descriptor import TensorDescriptor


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


WS_FLOATS = 8 << 20   # FP32 partials workspace (32 MiB)
MAX_TILES = 1024      # counters, one per output tile
MAX_BM = 256         # kernel limit; above it cuBLAS (BF16 layers) / SGLang's hi-lo GEMMs (router)
FALLBACK = "sglang"  # CONFIGS value: use cuBLAS / SGLang's hi-lo GEMMs for this shape
SCORED_M = (1, 8, 16, 32, 128, 256)

# (layer, m) -> (BN, BK, SPLIT, num_warps, num_stages, use_tma) or FALLBACK, for the scored m: H200
# tuning (harness/tune_bf16.py --tma, graph replay from cold L2, runs/tune-bf16-splitk_v3-1023-*.json).
# Any other m uses the config of the next scored m up (its BM bucket still covers m); none tuned -> FALLBACK.
# BF16 layers at m >= 128 stay on cuBLAS (ours 0.3-0.95x there).
CONFIGS: dict[tuple[str, int], tuple[int, int, int, int, int, int] | str] = {
    ("qkv_gate", 1): (64, 128, 4, 4, 4, 0),     # 1.07x
    ("qkv_gate", 8): (64, 128, 4, 4, 4, 0),     # 1.11x
    ("qkv_gate", 16): (64, 128, 4, 4, 4, 0),    # 1.15x
    ("qkv_gate", 32): (64, 128, 4, 4, 4, 1),    # 1.10x
    ("o", 1): (64, 128, 1, 4, 6, 0),            # 1.18x
    ("o", 8): (64, 128, 1, 4, 6, 0),            # 1.04x
    ("o", 16): (32, 128, 1, 2, 6, 0),           # 1.07x
    ("o", 32): (64, 128, 1, 4, 6, 0),           # 1.07x
    ("pooler", 1): (32, 256, 1, 4, 6, 0),       # 1.16x
    ("pooler", 8): (32, 256, 1, 2, 6, 1),       # 1.12x
    ("pooler", 16): (32, 512, 1, 2, 4, 0),      # 1.16x
    ("pooler", 32): (64, 128, 4, 4, 3, 1),      # 1.13x
    ("unpooler_slice", 1): (64, 128, 8, 4, 6, 0),  # 1.34x
    ("unpooler_slice", 8): (32, 128, 4, 2, 6, 0),  # 1.25x
    ("unpooler", 16): FALLBACK,                 # tie with cuBLAS (0.99-1.00x)
    ("unpooler", 32): FALLBACK,
    ("router", 1): (32, 128, 16, 2, 3, 0),      # 1.63x
    ("router", 8): (32, 128, 16, 4, 4, 0),      # 3.85x
    ("router", 16): (32, 128, 16, 2, 3, 0),     # 2.48x
    ("router", 32): (16, 128, 16, 2, 4, 0),     # 2.34x
    ("router", 128): (16, 64, 16, 4, 3, 0),     # 1.43x
    ("router", 256): FALLBACK,                  # tuner 1.02x, okc H200 0.933x: keep SGLang's hi/lo GEMMs
}


@triton.jit
def _skinny_splitk(x_ptr, w_src, out_ptr, ws_ptr, cnt_ptr, M,
                   stride_xm, stride_wn, stride_om,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   SPLIT: tl.constexpr, K_PER_SPLIT: tl.constexpr, STAGES: tl.constexpr,
                   W_FP32: tl.constexpr, USE_TMA: tl.constexpr):
    """w_src: the weight pointer, or with USE_TMA a host TensorDescriptor of block [BN, BK] (TMA loads)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rn = tl.arange(0, BN)
    offs_n = pid_n * BN + rn
    offs_m = tl.arange(0, BM)
    m_mask = offs_m < M
    k0 = pid_k * K_PER_SPLIT
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for kk in tl.range(0, K_PER_SPLIT, BK, num_stages=STAGES):
        offs_k = k0 + kk + tl.arange(0, BK)
        if USE_TMA:
            w = w_src.load([pid_n * BN, k0 + kk])
        else:
            w = tl.load(w_src + offs_n[:, None] * stride_wn + offs_k[None, :], eviction_policy="evict_first")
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
        tile: tl.constexpr = BN * BM
        ws_tile = ws_ptr + pid_n * SPLIT * tile
        tl.store(ws_tile + pid_k * tile + rn[:, None] * BM + offs_m[None, :], acc,
                 mask=m_mask[None, :], cache_modifier=".cg")
        tl.debug_barrier()
        done = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
        if done == SPLIT - 1:
            rs = tl.arange(0, SPLIT)
            parts = tl.load(ws_tile + rs[:, None, None] * tile + rn[None, :, None] * BM + offs_m[None, None, :],
                            mask=m_mask[None, None, :], other=0.0, cache_modifier=".cg")
            total = tl.sum(parts, axis=0)
            tl.store(out_ptrs, total.to(out_ptr.dtype.element_ty), mask=m_mask[None, :])
            tl.atomic_xchg(cnt_ptr + pid_n, 0, sem="relaxed", scope="gpu")


def bucket(m):
    return max(16, triton.next_power_of_2(m))


def launch(x, w, out, state, m, n, k, cfg):
    bn, bk, split, warps, stages = cfg[:5]
    use_tma = len(cfg) > 5 and bool(cfg[5])
    bm = bucket(m)
    assert n % bn == 0 and k % (bk * split) == 0 and n // bn <= MAX_TILES and n * bm * split <= WS_FLOATS
    src = w
    if use_tma:
        key = (w.data_ptr(), n, bn, bk)
        src = state["desc"].get(key)
        if src is None:
            src = state["desc"][key] = TensorDescriptor.from_tensor(w[:n], [bn, bk])
    _skinny_splitk[(n // bn, split)](
        x, src, out, state["ws"], state["cnt"], m,
        x.stride(0), w.stride(0), out.stride(0),
        BM=bm, BN=bn, BK=bk, SPLIT=split, K_PER_SPLIT=k // split, STAGES=stages,
        W_FP32=w.dtype == torch.float32, USE_TMA=use_tma, num_warps=warps)
    return out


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
        "desc": {},  # TMA descriptors of the static weights, built on first use
    }


def kernel_fn(data, state):
    cfg = data["config"]
    x, layer, m, n, k = data["x"], cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    w = state[layer]
    w_fp32 = w.dtype == torch.float32
    key = f"{layer}_slice" if n != w.shape[0] else layer
    plan = next((CONFIGS.get((key, s), FALLBACK) for s in SCORED_M if s >= m), FALLBACK)
    if m > MAX_BM or plan == FALLBACK:
        if w_fp32:  # SGLang's path above 8 tokens: two BF16 GEMMs on the hi/lo split, FP32 accumulation
            acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
            acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
            return acc
        return _bf16_gemm_dispatch_impl(x, w[:n], None)  # SGLang's own BF16 GEMM dispatch (cuBLAS)
    out = torch.empty((m, n), dtype=torch.float32 if w_fp32 else torch.bfloat16, device=x.device)
    return launch(x, w, out, state, m, n, k, plan)
