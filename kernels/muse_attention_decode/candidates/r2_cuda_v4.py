# okc: problem=muse_attention_decode
"""r2_cuda_v4: v8 (Triton) plus a CUDA split-KV gather-pipeline kernel (sm_90a) for the full-attention layers.

New path (`_CU`, compiled once with load_inline): one launch per call, grid = one CTA per SM.
  * Work = units (request, KV-head pair) of n keys each, concatenated; CTA g owns keys [gT/G, (g+1)T/G), so the
    load is balanced exactly whatever the per-request lengths; a CTA's range may cover several unit segments.
  * Warp roles: NPW producer warps stream the page table (4 B cp.async, nst tiles ahead in a 2*nst-slot ring) and
    the 128 B K and V rows (16 B cp.async.cg, XOR-swizzled = the wgmma 128 B swizzle layout) into an nst-stage ring
    of 64-key stages; full/empty mbarriers per stage (cp.async.mbarrier.arrive.noinc completes a stage). One warp can
    keep only a few KB of cp.async in flight, so several producer warps are needed (measured: 1 -> 4 warps 2.5x).
  * Consumers take alternate stages (parity sets, each with its own online softmax, combined at the segment end):
    one stage's dependent chain (wait, MMA, softmax, MMA) is thousands of cycles, so throughput needs two stages
    in flight, not more warps on the same stage.
  * Decode (q_len 1), 2 x 4 consumer warps, each takes 16 keys of its stages for all 16 query rows (both KV heads):
    S = Q_blockdiag K^T and O^T = V^T P^T with f16 mma.sync m16n8k16 (Q f16; K/V E4M3 -> f16x2 by cvt straight from
    the ldmatrix registers, no per-warp redundancy since warps own different keys). sm_90 has no FP8 mma.sync
    (ptxas emulates it with conversions + HMMA), so FP8 tensor math only goes through wgmma.
  * Verify (q_len 8), 4 consumer warpgroups = KV head (64 rows = 8 tokens x 8 heads = one wgmma M atom) x stage
    parity: S = Q K^T by wgmma m64n64k32 E4M3 (both operands in smem), V converted once per stage to a K-major f16
    V^T tile, O += P V by wgmma m64n64k16 f16 with P from registers (FA3's structure; P stays f16, more exact than
    FA3's E4M3 P).
  * Segment start: consumers build queries (RMSNorm, RoPE) and the block's new K/V rows in smem; the CTA owning the
    first new key stores them at cache_loc; new keys are read from smem, never from the cache.
  * Segment end: a unit inside one CTA is finished in place (RMSNorm x sigmoid(gate)); otherwise each CTA stores a
    normalized partial + lse; the unit's CTAs whose last segment it is wait on a self-resetting counter and each
    merges a slice of the rows (parallel merge; one CTA never reads all partials).
Everything else (sliding decode, small-batch sliding verify, fallbacks) is v8 unchanged.

v8 notes:

Decode, grid (split, KV-head pair, request). Each program:
  1. recomputes its pair's queries from qkv: RMSNorm, x 5.473, RoPE on sliding layers (cos/sin after an
     exact two-constant 2*pi reduction of the reference's fp32 angle, then sin/cos.approx), as a
     block-diagonal Q [16, 128]: row g (query head hp*16+g) is nonzero only in KV head g // 8's columns;
  2. old keys [window start, seq_len) are split evenly over the NS programs; the last one also owns the
     new key: it normalizes/RoPEs it, stores E4M3 k/v at cache_loc, barriers, and reads it back as an
     ordinary row (no other program reads rows >= seq_len);
  3. streams 128 B cache rows (both KV heads of the pair) through the page table; S = Q K_rowᵀ is exact
     per head; online softmax (exp2), fp16 MMA operands (K/V upconverted from E4M3), fp32 accumulation;
  4. writes a normalized partial + log-sum-exp; self-resetting counters elect mergers in two levels: the last
     program of each group of GS splits merges the group (vectorized loads) into a level-2 partial, and the
     last group merger per (request, pair) merges the groups and applies RMSNorm x sigmoid(gate). Many
     splits (batch-1 full layers) then cost two small merges instead of one large serial one.
Sliding-window verify at small batch runs the same kernel per block token: program (split, pair, token r of
request b = r // 8) attends the window of position seq_len + j; each token's tail program writes all 8 new
rows (identical bytes from every writer) before reading the ones it needs, so no cross-program ordering.
The 8 tokens' windows overlap, so the repeated K/V reads come from L2.
Other verify shapes: _prologue (q/k norm, RoPE, E4M3 q, E4M3 k/v stored at cache_loc) -> SGLang's FA3 kernel on the
paged cache (as the baseline calls it) -> _epilogue (RMSNorm x sigmoid(gate)). 5 graph nodes vs SGLang's 8.
"""

import os

import torch
import triton
from torch.utils.cpp_extension import load_inline
from sgl_kernel.flash_attn import flash_attn_with_kvcache
import triton.language as tl
from triton.language.extra import libdevice

LOG2E = 1.4426950408889634
RMS_EPS = 1e-5
WS_FLOATS = 16 << 20       # fp32 partial outputs (64 MiB)
MAX_GROUPS = 1 << 16       # counters, one per (request, KV-head pair)
# Decode configs, (block keys, pipeline stages, target programs, warps, max splits, merge group), H200 sweeps
# (runs/attn-sweep-*.txt). Classes are batch ranges so nearby shapes land on a tuned neighbour.
SLIDING = (64, 3, 264, 4, 16, 16)
FULL_SMALL = (128, 3, 528, 4, 256, 16) # batch <= 2: latency-bound, as many splits as the merge allows
FULL_BIG = (128, 3, 792, 4, 128, 128)  # batch > 2: bandwidth-bound, ~3 waves of 2 programs per SM
TOKEN_VERIFY_MAX_BATCH = 4  # sliding verify with batch <= this: the per-token fused kernel; else FA3
# Verify: FA3 num_splits per layer kind (0 = FA3's own heuristic)
VERIFY_SPLITS = {"sliding": 0, "full": 0}
# CUDA gather-pipeline kernel (r2): (use on full layers, use on sliding layers, pipeline stages, min keys per CTA,
# producer warps). Classes the kernel does not win keep v8's path (Triton decode, per-token sliding verify, FA3).
CUDA_DEC = (1, 0, 8, 256, 8)
CUDA_VER = (1, 0, 8, 256, 4)
R2_DEBUG = 0  # 1: consumers skip the math (gather-only diagnostic timing; wrong outputs)
_STATE = {}


def _state(device):
    st = _STATE.get(device)
    if st is None:
        st = _STATE[device] = {
            "o": torch.empty(WS_FLOATS, dtype=torch.float32, device=device),
            "l": torch.empty(WS_FLOATS // 64, dtype=torch.float32, device=device),
            "o2": torch.empty(WS_FLOATS // 4, dtype=torch.float32, device=device),
            "l2": torch.empty(WS_FLOATS // 256, dtype=torch.float32, device=device),
            "cnt": torch.zeros(MAX_GROUPS, dtype=torch.int32, device=device),
            "cnt1": torch.zeros(MAX_GROUPS * 16, dtype=torch.int32, device=device),
            "invf": {},
            "cnt2": torch.zeros(MAX_GROUPS, dtype=torch.int32, device=device),
            "done2": torch.zeros(MAX_GROUPS, dtype=torch.int32, device=device),
            "nsm": torch.cuda.get_device_properties(device).multi_processor_count,
        }
    return st


def _inv_freq(st, theta, device):
    f = st["invf"].get(theta)
    if f is None:  # the same expression as the reference's RoPE
        f = st["invf"][theta] = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
    return f


_CU = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace r2 {

constexpr int TK = 64;                    // keys per pipeline stage
constexpr int DBG_GATHER_ONLY = 1;       // Params.dbg bit: consumers skip the math (diagnostic timing only)
constexpr int SCRATCH = 8 * 1056;         // floats: decode cross-warp combine / merge scratch
constexpr unsigned FULLM = 0xffffffffu;

struct Params {
  const __nv_bfloat16* qkv; const long long* loc; uint8_t* kc; uint8_t* vc;
  const int* pt; const int* seq; const float* ks; const float* vs; const float* invf;
  __nv_bfloat16* out; float* ws_o; float* ws_l; int* cnt; int* done;
  long long qkv_stride, pt_stride;
  int B, HKV, page, window, rope, G, nst, npw, dbg;
  float qk_scale, eps;
};

// ------------------------------------------------------------------------------------------ PTX helpers
__device__ __forceinline__ uint32_t sa(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ void mbar_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void cp_arrive_noinc(uint32_t b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
// D += A(16x32 e4m3, row) * B(32x8 e4m3, col), fp32 accumulate
__device__ __forceinline__ void mma_f8(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// D += A(16x16 f16, row) * B(16x8 f16, col), fp32 accumulate
__device__ __forceinline__ void mma_f16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// two e4m3 (low byte = first) -> f16x2 (low half = first)
__device__ __forceinline__ uint32_t f8x2_h2(uint32_t v) {
  uint32_t r; unsigned short s = (unsigned short)(v & 0xffffu);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(s)); return r;
}
// (lo, hi) fp32 -> two e4m3 in 16 bits, lo in the low byte
__device__ __forceinline__ uint32_t f2_e4m3x2(float lo, float hi) {
  unsigned short r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return (uint32_t)r;
}
__device__ __forceinline__ uint32_t h2pack(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h);
}

// ------------------------------------------------------------------------------------------ wgmma (sm_90a)
// Shared-memory matrix descriptor: K-major operand in the 128 B swizzle layout (8-row atoms of 1024 B, 16 B chunk
// index XOR row % 8 -- exactly how the producer stores K rows), stride between 8-row groups 1024 B.
__device__ __forceinline__ uint64_t gdesc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// D[64x64] (+)= A[64x32 e4m3, smem] * B[64x32 e4m3, smem]^T
__device__ __forceinline__ void wg_qk(float* d, uint64_t da, uint64_t db, int accum) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(da), "l"(db), "r"(accum));
}
// D[64x32] (+)= A[64x32 e4m3, smem] * B[32x32 e4m3, smem]^T
__device__ __forceinline__ void wg_qk32(float* d, uint64_t da, uint64_t db, int accum) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %18, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(da), "l"(db), "r"(accum));
}
// D[64x64] += A[64x16 f16, registers] * B[64x16 f16, smem K-major]^T
__device__ __forceinline__ void wg_pv(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}

// ------------------------------------------------------------------------------------------ work partition
// Work items are units (request b, KV-head pair hp), each n_b keys long (full: seq+L; sliding: the union of the
// block's windows). The CTAs split the concatenated key range of all units evenly (global partition), so a CTA
// may own the tail of one unit and the head of the next: each (unit, CTA) intersection is a segment.
struct Seg { long long us; int b, hp, n, lo, hi, seq, base; };

struct Work {
  const long long* GP; const int* seqs; long long lo, hi; int B, pairs, L;
  __device__ __forceinline__ void at(long long x, Seg& s) const {
    int a = 0, z = B - 1;
    while (a < z) { int mid = (a + z + 1) >> 1; if (GP[mid] <= x) a = mid; else z = mid - 1; }
    long long n = (GP[a + 1] - GP[a]) / pairs;
    int hp = (int)((x - GP[a]) / n);
    s.b = a; s.hp = hp; s.n = (int)n; s.us = GP[a] + (long long)hp * n;
    s.lo = (int)(x - s.us);
    long long h = hi - s.us; s.hi = (int)(h < n ? h : n);
    s.seq = seqs[a]; s.base = s.seq + L - s.n;
  }
};

struct TileIt {
  Seg s; int k; bool valid;
  __device__ __forceinline__ void init(const Work& w) { valid = w.lo < w.hi; if (valid) { w.at(w.lo, s); k = s.lo; } }
  __device__ __forceinline__ void next(const Work& w) {
    k += TK;
    if (k >= s.hi) { long long x = s.us + s.hi; if (x >= w.hi) valid = false; else { w.at(x, s); k = s.lo; } }
  }
};

// ------------------------------------------------------------------------------------------ producer
// Producer threads ptid in [0, PTN) (PTN = 32 x producer warps). Page-table slice of a tile: 4 B cp.async into a ring.
__device__ __forceinline__ void issue_pt(const Params& p, const TileIt& it, int* ring, int ptid, int PTN) {
  if (!it.valid) return;
  const int* row = p.pt + (long long)it.s.b * p.pt_stride;
  for (int r = ptid; r < TK; r += PTN) {
    const int key = it.k + r;
    if (key < it.s.hi) {
      const int pos = it.s.base + key;
      if (pos < it.s.seq) cp4(sa(ring + r), row + (p.page == 1 ? pos : pos / p.page));
    }
  }
}

__device__ __forceinline__ long long row_off(const Params& p, const TileIt& it, const int* ring, int r, int pos) {
  const long long rowi = p.page == 1 ? (long long)ring[r] : (long long)ring[r] * p.page + pos % p.page;
  return rowi * ((long long)p.HKV * 64) + (long long)it.s.hp * 128;
}

// 16 B cp.async.cg per lane (8 per 128 B row) into XOR-swizzled 128 B rows (the wgmma 128 B swizzle layout); the
// stage's full barrier completes through cp.async.mbarrier.arrive.noinc (one per producer thread).
__device__ __forceinline__ void issue_kv(const Params& p, const TileIt& it, uint8_t* st, const int* ring, int ptid,
                                         int PTN, uint32_t full) {
  const int c = ptid & 7, step = PTN >> 3;
  const uint32_t sK = sa(st), sV = sK + TK * 128;
  for (int r = ptid >> 3; r < TK; r += step) {
    const int key = it.k + r;
    const uint32_t dst = r * 128 + ((c ^ (r & 7)) << 4);
    if (key < it.s.hi) {
      const int pos = it.s.base + key;
      if (pos < it.s.seq) {  // new rows (pos >= seq) come from the consumers' own copy
        const long long off = row_off(p, it, ring, r, pos) + c * 16;
        cp16(sK + dst, p.kc + off, 16);
        cp16(sV + dst, p.vc + off, 16);
      }
    } else {  // past the segment: zero fill (masked keys must not hold NaN bit patterns)
      cp16(sK + dst, p.kc, 0);
      cp16(sV + dst, p.vc, 0);
    }
  }
  cp_arrive_noinc(full);
}

// ------------------------------------------------------------------------------------------ prologue math
__device__ __forceinline__ float2 norm_rope(__nv_bfloat162 x2, int lane, int pos, const Params& p, float mul) {
  float2 x = __bfloat1622float2(x2);
  float ss = x.x * x.x + x.y * x.y;
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(FULLM, ss, o);
  const float inv = rsqrtf(ss * (1.f / 64.f) + p.eps);
  x.x *= inv; x.y *= inv;
  if (p.rope) {  // reference angle in fp32, exact two-constant 2*pi reduction, then MUFU sin/cos
    const float ang = (float)pos * p.invf[lane];
    const float kk = rintf(ang * 0.15915494309189535f);
    float r = fmaf(-kk, 6.28125f, ang);
    r = fmaf(-kk, 1.9353071795864769e-3f, r);
    float sn, cs; __sincosf(r, &sn, &cs);
    const float e = x.x * cs - x.y * sn, o = x.x * sn + x.y * cs;
    x.x = e; x.y = o;
  }
  x.x *= mul; x.y *= mul;
  return x;
}

// RMSNorm (inv given) x sigmoid(gate) -> bf16 out, ND consecutive dims from d0
template <int ND>
__device__ __forceinline__ void write_out(const Params& p, long long tok, int head, int d0, const float* o, float inv) {
  const int HQ = 8 * p.HKV;
  const __nv_bfloat16* gp = p.qkv + tok * p.qkv_stride + (long long)(HQ + 2 * p.HKV) * 64 + head * 64 + d0;
  __nv_bfloat16* op = p.out + (tok * HQ + head) * 64 + d0;
#pragma unroll
  for (int i = 0; i < ND; i += 2) {
    const float2 gt = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + i));
    const float a = o[i] * inv / (1.f + ex2(-gt.x * 1.4426950408889634f));
    const float b = o[i + 1] * inv / (1.f + ex2(-gt.y * 1.4426950408889634f));
    *reinterpret_cast<__nv_bfloat162*>(op + i) = __floats2bfloat162_rn(a, b);
  }
}

// ------------------------------------------------------------------------------------------ merge
// Rows [r_lo, r_hi) of unit u from its c partials (slots u+g0 .. u+g0+c-1): o (normalized) and lse (log2).
template <int L, int NCT>
__device__ void merge_rows(const Params& p, const Seg& sg, int u, int g0, int c, int r_lo, int r_hi, float vsc,
                           float* scratch, int tid) {
  constexpr int R = 16 * L, RBLK = NCT / 16;
  for (int r0 = r_lo; r0 < r_hi; r0 += RBLK) {
    const int nr = min(RBLK, r_hi - r0), items = nr * 16, PS = NCT / items;
    const int item = tid % items, pg = tid / items;
    const int rho = r0 + item / 16, d4 = (item & 15) * 4;
    float m = -INFINITY, s = 0.f;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    if (pg < PS) {
      for (int p0 = pg; p0 < c; p0 += 8 * PS) {
        float lv[8]; float4 ov[8];
#pragma unroll
        for (int q = 0; q < 8; q++) {
          const int pp = p0 + q * PS;
          if (pp < c) {
            const long long slot = (long long)u + g0 + pp;
            lv[q] = __ldcg(p.ws_l + slot * R + rho);
            ov[q] = __ldcg(reinterpret_cast<const float4*>(p.ws_o + (slot * R + rho) * 64 + d4));
          } else { lv[q] = -INFINITY; ov[q] = make_float4(0.f, 0.f, 0.f, 0.f); }
        }
#pragma unroll
        for (int q = 0; q < 8; q++) {
          if (lv[q] == -INFINITY) continue;
          if (lv[q] > m) { const float sc = ex2(m - lv[q]); s *= sc; a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc; m = lv[q]; }
          const float wt = ex2(lv[q] - m);
          s += wt; a.x += wt * ov[q].x; a.y += wt * ov[q].y; a.z += wt * ov[q].z; a.w += wt * ov[q].w;
        }
      }
    }
    bar_sync(1, NCT);
    float* e = scratch + tid * 6;
    e[0] = m; e[1] = s; e[2] = a.x; e[3] = a.y; e[4] = a.z; e[5] = a.w;
    bar_sync(1, NCT);
    float o[4] = {0.f, 0.f, 0.f, 0.f};
    if (tid < items) {
      float M = -INFINITY;
      for (int q = 0; q < PS; q++) M = fmaxf(M, scratch[(q * items + tid) * 6]);
      float S = 0.f;
      for (int q = 0; q < PS; q++) {
        const float* f = scratch + (q * items + tid) * 6;
        if (f[0] == -INFINITY) continue;
        const float wt = ex2(f[0] - M);
        S += wt * f[1]; o[0] += wt * f[2]; o[1] += wt * f[3]; o[2] += wt * f[4]; o[3] += wt * f[5];
      }
      const float inv = S > 0.f ? vsc / S : 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) o[i] *= inv;
    }
    float ss = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3];
#pragma unroll
    for (int x = 1; x < 16; x <<= 1) ss += __shfl_xor_sync(FULLM, ss, x);
    if (tid < items) {
      const long long tok = (long long)sg.b * L + rho / 16;
      write_out<4>(p, tok, sg.hp * 16 + (rho & 15), d4, o, rsqrtf(ss * (1.f / 64.f) + p.eps));
    }
  }
}

// After a segment's partial is stored: count it; the unit's mergers (CTAs g0 .. g1-1, for which this unit is the
// last segment) wait for all c partials and each merge a slice of the rows; the last one resets the counters.
template <int L, int NCT>
__device__ void publish(const Params& p, const Seg& sg, int u, int g, int g0, int c, float vsc, float* scratch, int tid) {
  constexpr int R = 16 * L;
  __threadfence();
  bar_sync(1, NCT);
  if (tid == 0) atomicAdd(p.cnt + u, 1);
  const int K = c - 1, k = g - g0;
  if (k >= K) return;  // the last CTA of the unit: its next segment is waiting
  if (tid == 0) { while (ld_acquire(p.cnt + u) < c) __nanosleep(64); }
  bar_sync(1, NCT);
  const int RB = (R + K - 1) / K, r_lo = k * RB, r_hi = min(R, r_lo + RB);
  if (r_lo < r_hi) merge_rows<L, NCT>(p, sg, u, g0, c, r_lo, r_hi, vsc, scratch, tid);
  bar_sync(1, NCT);
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(p.done + u, 1) == K - 1) { atomicExch(p.cnt + u, 0); atomicExch(p.done + u, 0); }
  }
}

// ------------------------------------------------------------------------------------------ the kernel
template <int L> struct Cfg {
  static constexpr int NCW = (L == 1) ? 8 : 16;  // consumer warps: 2 stage parities x (4 decode warps | 2 verify warpgroups)
  static constexpr int NCT = NCW * 32;
  static constexpr int MAXPW = (L == 1) ? 8 : 4;  // producer warps (verify: 640 threads -> <= 102 registers)
  static constexpr int NTMAX = NCT + 32 * MAXPW;
  static constexpr int R = 16 * L;              // query rows per unit
};
constexpr int RSTR = 128, STAGE = TK * 256;     // 128 B swizzled K rows then V rows per stage

__host__ __device__ inline size_t al128(size_t x) { return (x + 127) & ~(size_t)127; }
__host__ __device__ inline size_t al1024(size_t x) { return (x + 1023) & ~(size_t)1023; }
struct Layout { size_t st, ring, bars, q, vt, nk, nv, scr, gp, seq, total; };
// Offsets from a 1024 B aligned base (the 128 B swizzle atom of wgmma operands); total includes the alignment slack.
__host__ __device__ inline Layout layout(int L, int nst, int B) {
  Layout y; size_t o = 0;
  y.st = o; o = al1024(o + (size_t)nst * STAGE);
  y.q = o; o = al1024(o + (L == 1 ? 2048 : 8192));
  y.vt = o; o = al1024(o + (L == 1 ? 0 : 4 * 8192));  // verify: V^T f16, 2 heads x double buffer
  y.ring = o; o = al128(o + (size_t)2 * nst * TK * 4);
  y.bars = o; o = al128(o + (size_t)nst * 4 * 8);
  y.nk = o; o = al128(o + (size_t)L * 128);
  y.nv = o; o = al128(o + (size_t)L * 128);
  y.scr = o; o = al128(o + (size_t)SCRATCH * 4);
  y.gp = o; o = al128(o + (size_t)(B + 1) * 8);
  y.seq = o; o = al128(o + (size_t)B * 4);
  y.total = o + 1024;
  return y;
}

template <int L>
__global__ void __launch_bounds__(Cfg<L>::NTMAX, 1) attn_kernel(const Params p) {
  constexpr int NCW = Cfg<L>::NCW, NCT = Cfg<L>::NCT, R = Cfg<L>::R;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (sa(smem_raw) & 1023)) & 1023);
  const int nst = p.nst, RS = 2 * nst, PTN = 32 * p.npw;
  const Layout ly = layout(L, nst, p.B);
  uint8_t* stages = smem + ly.st;
  int* ring = reinterpret_cast<int*>(smem + ly.ring);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + ly.bars);
  uint8_t* Qs = smem + ly.q;
  uint8_t* vts = smem + ly.vt;
  uint8_t* newk = smem + ly.nk;
  uint8_t* newv = smem + ly.nv;
  float* scratch = reinterpret_cast<float*>(smem + ly.scr);
  long long* GP = reinterpret_cast<long long*>(smem + ly.gp);
  int* seqs = reinterpret_cast<int*>(smem + ly.seq);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int pairs = p.HKV >> 1;
  // barriers: full[nst] (producer threads), empty[nst] (consumer warps), ptb[2 nst] (page-table ring slots)
  const uint32_t full0 = sa(bars), empty0 = full0 + nst * 8, ptb0 = full0 + 2 * nst * 8;

  if (tid == 0) {
    for (int i = 0; i < nst; i++) { mbar_init(full0 + i * 8, PTN); mbar_init(empty0 + i * 8, NCW / 2); }
    for (int i = 0; i < RS; i++) mbar_init(ptb0 + i * 8, PTN);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int b = tid; b < p.B; b += blockDim.x) seqs[b] = p.seq[b];
  __syncthreads();
  if (warp == 0) {
    long long run = 0;
    for (int b0 = 0; b0 < p.B; b0 += 32) {
      const int b = b0 + lane;
      long long v = 0;
      if (b < p.B) {
        const int sq = seqs[b];
        const int base = p.window ? max(0, sq - p.window + 1) : 0;
        v = (long long)(sq + L - base) * pairs;
      }
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { long long t = __shfl_up_sync(FULLM, v, o); if (lane >= o) v += t; }
      if (b < p.B) GP[b + 1] = run + v;
      run += __shfl_sync(FULLM, v, 31);
    }
    if (lane == 0) GP[0] = 0;
  }
  __syncthreads();
  const long long T = GP[p.B];
  const int Gp = (int)((long long)p.G < T ? (long long)p.G : T);
  const int g = blockIdx.x;
  if (g >= Gp) return;
  Work w;
  w.GP = GP; w.seqs = seqs; w.B = p.B; w.pairs = pairs; w.L = L;
  w.lo = (long long)g * T / Gp; w.hi = (long long)(g + 1) * T / Gp;

  if (warp >= NCW) {  // ------------------------------------------------------------ producer warps
    // Page-table slices run nst tiles ahead in a 2*nst-slot ring (slot j % RS): a slot is rewritten only after the
    // consumers released the tile that last used it, so producer warps need no barrier among themselves.
    const int ptid = tid - NCT;
    TileIt kv; kv.init(w);
    TileIt pf = kv;
    for (int j = 0; j < nst; j++) {
      issue_pt(p, pf, ring + j * TK, ptid, PTN);
      cp_arrive_noinc(ptb0 + j * 8);
      if (pf.valid) pf.next(w);
    }
    int s = 0, rs = 0; uint32_t ph = 0, rph = 0;
    while (kv.valid) {
      mbar_wait(ptb0 + rs * 8, rph);
      mbar_wait(empty0 + s * 8, ph ^ 1);
      issue_kv(p, kv, stages + s * STAGE, ring + rs * TK, ptid, PTN, full0 + s * 8);
      const int ps = rs + nst < RS ? rs + nst : rs + nst - RS;
      issue_pt(p, pf, ring + ps * TK, ptid, PTN);
      cp_arrive_noinc(ptb0 + ps * 8);
      if (pf.valid) pf.next(w);
      kv.next(w);
      if (++s == nst) { s = 0; ph ^= 1; }
      if (++rs == RS) { rs = 0; rph ^= 1; }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    return;
  }

  // -------------------------------------------------------------------------------------- consumer warps
  const int g8 = lane >> 2, t4 = lane & 3, r8 = lane & 7, mi = lane >> 3, co = mi & 1;
  const float ksc = *p.ks, vsc = *p.vs;
  const float qk = p.qk_scale * ksc;
  const int HQ = 8 * p.HKV;
  TileIt it; it.init(w);
  int s = 0, tix = 0; uint32_t ph = 0;  // tix: stage counter; consumers of parity par take the stages tix % 2 == par
  while (it.valid) {
    const Seg sg = it.s;
    const int u = sg.b * pairs + sg.hp;
    // ---- segment start: queries (and the block's new K/V rows if this segment holds them) into smem
    bar_sync(1, NCT);
    for (int rho = warp; rho < R; rho += NCW) {
      const int j = rho >> 4, hh = rho & 15;
      const long long tok = (long long)sg.b * L + j;
      const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + tok * p.qkv_stride + (sg.hp * 16 + hh) * 64 + 2 * lane);
      const float2 y = norm_rope(x2, lane, sg.seq + j, p, 1.f);
      if constexpr (L == 1) {  // decode: f16 [16 rows x 64] (row = query head within the pair)
        *reinterpret_cast<uint32_t*>(Qs + rho * 128 + 4 * lane) = h2pack(y.x, y.y);
      } else {  // verify: E4M3 wgmma A tile, row = token*8 + head-in-KV-head, 128 B = KV head 0 | KV head 1, swizzled
        const int row = j * 8 + (hh & 7), byte = 64 * (hh >> 3) + 2 * lane;
        *reinterpret_cast<uint16_t*>(Qs + row * 128 + (((byte >> 4) ^ (row & 7)) << 4) + (byte & 15)) =
            (uint16_t)f2_e4m3x2(y.x, y.y);
      }
    }
    if (sg.base + sg.hi > sg.seq) {
      const bool writer = sg.lo <= sg.n - L;  // owns the first new key: stores the block's rows to the cache
      for (int x = warp; x < 2 * L; x += NCW) {
        const int j = x >> 1, h = x & 1;
        const long long tok = (long long)sg.b * L + j;
        const __nv_bfloat16* src = p.qkv + tok * p.qkv_stride + (long long)HQ * 64 + (2 * sg.hp + h) * 64 + 2 * lane;
        const float2 kf = norm_rope(*reinterpret_cast<const __nv_bfloat162*>(src), lane, sg.seq + j, p, 1.f);
        const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + p.HKV * 64));
        const uint16_t k8 = (uint16_t)f2_e4m3x2(kf.x / ksc, kf.y / ksc), v8 = (uint16_t)f2_e4m3x2(vf.x / vsc, vf.y / vsc);
        const int byte = 64 * h + 2 * lane;
        const int off = j * 128 + (((byte >> 4) ^ (j & 7)) << 4) + (byte & 15);
        *reinterpret_cast<uint16_t*>(newk + off) = k8;
        *reinterpret_cast<uint16_t*>(newv + off) = v8;
        if (writer) {
          const long long go = (p.loc[tok] * p.HKV + 2 * sg.hp + h) * 64 + 2 * lane;
          *reinterpret_cast<uint16_t*>(p.kc + go) = k8;
          *reinterpret_cast<uint16_t*>(p.vc + go) = v8;
        }
      }
    }
    fence_async_smem();  // verify's Q tile is read by wgmma (async proxy)
    bar_sync(1, NCT);

    if constexpr (L == 1) {
      // ================================================================ decode: 16 query rows, keys split over warps
      // Warps 0-3 take the even stages, 4-7 the odd ones (two stages in flight); warp w & 3 takes keys 16(w & 3)..+15.
      // Q block-diagonal [16 x 128] f16 (row g: head-0 query g on dims 0-63; row g+8: head-1 query g on dims 64-127).
      // MMA k-slot order inside each 16-dim chunk: slots 2t,2t+1 <-> dims 4t,4t+1 and slots 2t+8,2t+9 <-> dims
      // 4t+2,4t+3, so one ldmatrix register (4 consecutive E4M3 key bytes) converts straight into b0, b1.
      uint32_t qa[8][2];
#pragma unroll
      for (int c = 0; c < 8; c++) {
        const uint8_t* q = Qs + (c < 4 ? g8 : 8 + g8) * 128 + (16 * (c & 3) + 4 * t4) * 2;
        qa[c][0] = *reinterpret_cast<const uint32_t*>(q);
        qa[c][1] = *reinterpret_cast<const uint32_t*>(q + 4);
      }
      float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
      float acc[2][4][4];  // [head][dim tile][frag]: O^T rows = dims (16mt+2g, +1), cols = queries (2t, 2t+1)
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int mt = 0; mt < 4; mt++)
#pragma unroll
          for (int e = 0; e < 4; e++) acc[h][mt][e] = 0.f;
      do {
        const int k0 = it.k;
        if ((tix++ & 1) != (warp >> 2)) {
          if (++s == nst) { s = 0; ph ^= 1; }
          it.next(w);
          continue;
        }
        mbar_wait(full0 + s * 8, ph);
        if (p.dbg & DBG_GATHER_ONLY) {
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + s * 8);
          if (++s == nst) { s = 0; ph ^= 1; }
          it.next(w);
          continue;
        }
        const uint8_t* st = stages + s * STAGE;
        const int kb = (warp & 3) * 16;
        const int row = kb + r8 + ((mi >> 1) << 3);
        const int key = k0 + row, pos = sg.base + key;
        uint32_t aK, aV; int swz;
        if (pos >= sg.seq && key < sg.hi) { const int j = pos - sg.seq; aK = sa(newk) + j * 128; aV = sa(newv) + j * 128; swz = j & 7; }
        else { aK = sa(st) + row * RSTR; aV = sa(st + TK * RSTR) + row * RSTR; swz = row & 7; }
        float S[2][4];
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
          for (int e = 0; e < 4; e++) S[j][e] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
          uint32_t r[4];  // (keys 0-7, chunk 2ks), (0-7, 2ks+1), (8-15, 2ks), (8-15, 2ks+1)
          ldsm4(aK + (((2 * ks + co) ^ swz) << 4), r[0], r[1], r[2], r[3]);
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const int c = 2 * ks + (q & 1);
            const uint32_t A0 = c < 4 ? qa[c][0] : 0u, A1 = c < 4 ? 0u : qa[c][0];
            const uint32_t A2 = c < 4 ? qa[c][1] : 0u, A3 = c < 4 ? 0u : qa[c][1];
            mma_f16(S[q >> 1], A0, A1, A2, A3, f8x2_h2(r[q]), f8x2_h2(r[q] >> 16));
          }
        }
        uint32_t v[2][2][4];
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int cp = 0; cp < 2; cp++)
            ldsm4t(aV + (((4 * h + 2 * cp + co) ^ swz) << 4), v[h][cp][0], v[h][cp][1], v[h][cp][2], v[h][cp][3]);
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + s * 8);
        if (++s == nst) { s = 0; ph ^= 1; }
        // scores (log2 domain), mask past the segment end
        const bool tail = k0 + TK > sg.hi;
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
          for (int e = 0; e < 4; e++) {
            S[j][e] *= qk;
            if (tail && k0 + kb + 8 * j + 2 * t4 + (e & 1) >= sg.hi) S[j][e] = -INFINITY;
          }
        float mx0 = fmaxf(fmaxf(S[0][0], S[0][1]), fmaxf(S[1][0], S[1][1]));
        float mx1 = fmaxf(fmaxf(S[0][2], S[0][3]), fmaxf(S[1][2], S[1][3]));
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
        const float mn0 = fmaxf(m[0], mx0), mn1 = fmaxf(m[1], mx1);
        if (__any_sync(FULLM, mn0 > m[0] || mn1 > m[1])) {
          const float al0 = ex2(m[0] - (mn0 == -INFINITY ? 0.f : mn0));
          const float al1 = ex2(m[1] - (mn1 == -INFINITY ? 0.f : mn1));
          l[0] *= al0; l[1] *= al1;
          const float a00 = __shfl_sync(FULLM, al0, 8 * t4), a01 = __shfl_sync(FULLM, al0, 8 * t4 + 4);
          const float a10 = __shfl_sync(FULLM, al1, 8 * t4), a11 = __shfl_sync(FULLM, al1, 8 * t4 + 4);
#pragma unroll
          for (int mt = 0; mt < 4; mt++) {
            acc[0][mt][0] *= a00; acc[0][mt][1] *= a01; acc[0][mt][2] *= a00; acc[0][mt][3] *= a01;
            acc[1][mt][0] *= a10; acc[1][mt][1] *= a11; acc[1][mt][2] *= a10; acc[1][mt][3] *= a11;
          }
          m[0] = mn0; m[1] = mn1;
        }
        const float mu0 = m[0] == -INFINITY ? 0.f : m[0], mu1 = m[1] == -INFINITY ? 0.f : m[1];
#pragma unroll
        for (int j = 0; j < 2; j++) {
          S[j][0] = ex2(S[j][0] - mu0); S[j][1] = ex2(S[j][1] - mu0);
          S[j][2] = ex2(S[j][2] - mu1); S[j][3] = ex2(S[j][3] - mu1);
          l[0] += S[j][0] + S[j][1]; l[1] += S[j][2] + S[j][3];
        }
        // O^T[dims x queries] += V^T[dims x keys] P^T[keys x queries], per head
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const uint32_t b0 = h2pack(S[0][2 * h], S[0][2 * h + 1]), b1 = h2pack(S[1][2 * h], S[1][2 * h + 1]);
#pragma unroll
          for (int cp = 0; cp < 2; cp++) {
            const uint32_t x0 = __byte_perm(v[h][cp][0], 0, 0x3120), x1 = __byte_perm(v[h][cp][1], 0, 0x3120);
            const uint32_t x2 = __byte_perm(v[h][cp][2], 0, 0x3120), x3 = __byte_perm(v[h][cp][3], 0, 0x3120);
            mma_f16(acc[h][2 * cp], f8x2_h2(x0), f8x2_h2(x0 >> 16), f8x2_h2(x2), f8x2_h2(x2 >> 16), b0, b1);
            mma_f16(acc[h][2 * cp + 1], f8x2_h2(x1), f8x2_h2(x1 >> 16), f8x2_h2(x3), f8x2_h2(x3 >> 16), b0, b1);
          }
        }
        it.next(w);
      } while (it.valid && it.s.us == sg.us);
      // ---- segment end: combine the warps' partial softmax states in smem
#pragma unroll
      for (int h = 0; h < 2; h++) { l[h] += __shfl_xor_sync(FULLM, l[h], 1); l[h] += __shfl_xor_sync(FULLM, l[h], 2); }
      float* wm = scratch + warp * 1056;
      if (t4 == 0) { wm[g8] = m[0]; wm[8 + g8] = m[1]; wm[16 + g8] = l[0]; wm[24 + g8] = l[1]; }
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int mt = 0; mt < 4; mt++)
#pragma unroll
          for (int e = 0; e < 4; e++)
            wm[32 + (8 * h + 2 * t4 + (e & 1)) * 64 + 16 * mt + 2 * g8 + (e >> 1)] = acc[h][mt][e];
      bar_sync(1, NCT);
      const int rho = (tid >> 3) & 15, db = (tid & 7) * 8;  // threads 0-127 own (row, 8 dims); the rest only help sync
      float M = -INFINITY;
#pragma unroll
      for (int q = 0; q < NCW; q++) M = fmaxf(M, scratch[q * 1056 + rho]);
      const float Mu = M == -INFINITY ? 0.f : M;
      float Ls = 0.f, o[8];
#pragma unroll
      for (int d = 0; d < 8; d++) o[d] = 0.f;
#pragma unroll
      for (int q = 0; q < NCW; q++) {
        const float* f = scratch + q * 1056;
        const float wt = ex2(f[rho] - Mu);
        Ls += wt * f[16 + rho];
#pragma unroll
        for (int d = 0; d < 8; d++) o[d] += wt * f[32 + rho * 64 + db + d];
      }
      const float inv = Ls > 0.f ? 1.f / Ls : 0.f;
#pragma unroll
      for (int d = 0; d < 8; d++) o[d] *= inv;
      const int g0 = (int)min((long long)Gp - 1, (((long long)sg.us + 1) * Gp - 1) / T);
      const int g1 = (int)min((long long)Gp - 1, (((long long)sg.us + sg.n) * Gp - 1) / T);
      const int c = g1 - g0 + 1;
      if (c == 1) {
        float ss = 0.f;
#pragma unroll
        for (int d = 0; d < 8; d++) { o[d] *= vsc; ss += o[d] * o[d]; }
        ss += __shfl_xor_sync(FULLM, ss, 1); ss += __shfl_xor_sync(FULLM, ss, 2); ss += __shfl_xor_sync(FULLM, ss, 4);
        if (tid < 128) write_out<8>(p, (long long)sg.b, sg.hp * 16 + rho, db, o, rsqrtf(ss * (1.f / 64.f) + p.eps));
        bar_sync(1, NCT);  // scratch is reused by the next segment
      } else {
        const long long slot = (long long)u + g;
        if (tid < 128) {
          float* dst = p.ws_o + (slot * R + rho) * 64 + db;
          __stcg(reinterpret_cast<float4*>(dst), make_float4(o[0], o[1], o[2], o[3]));
          __stcg(reinterpret_cast<float4*>(dst + 4), make_float4(o[4], o[5], o[6], o[7]));
          if ((tid & 7) == 0) __stcg(p.ws_l + slot * R + rho, Ls > 0.f ? Mu + __log2f(Ls) : -INFINITY);
        }
        publish<L, NCT>(p, sg, u, g, g0, c, vsc, scratch, tid);
      }
    } else {
      // ================================================================ verify: wgmma, 4 warpgroups
      // Warpgroup wg = warp/4 owns KV head h = wg & 1 and the stages of parity par = wg >> 1 (two stages in flight per
      // head), with its own online-softmax state; the two parities of a head are combined at the segment end. Its 64
      // rows: wgmma row 16*wi + g <-> (token 2wi, head g), 16*wi + 8 + g <-> (token 2wi + 1, head g).
      const int wg = warp >> 2, h = wg & 1, par = wg >> 1, wi = warp & 3, j0 = 2 * wi;
      const uint32_t qbase = sa(Qs);
      float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
      float O[32];
#pragma unroll
      for (int i = 0; i < 32; i++) O[i] = 0.f;
      const int W = p.window;
      uint8_t* vt = vts + (2 * h + par) * 8192;  // this warpgroup's V^T tile (reused two stages later)
      do {
        const int k0 = it.k;
        if ((tix++ & 1) != par) {  // the other parity's stage
          if (++s == nst) { s = 0; ph ^= 1; }
          it.next(w);
          continue;
        }
        mbar_wait(full0 + s * 8, ph);
        if (p.dbg & DBG_GATHER_ONLY) {
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + s * 8);
          if (++s == nst) { s = 0; ph ^= 1; }
          it.next(w);
          continue;
        }
        uint8_t* st = stages + s * STAGE;
        const bool newt = sg.base + k0 + TK > sg.seq;
        const bool need = (k0 + TK > sg.hi) || newt || (W > 0 && sg.base + k0 <= sg.seq + L - 1 - W);
        if (newt) {  // the block's own rows were skipped by the producer: place them from smem
          for (int x = tid & 255; x < L * 16; x += 256) {
            const int j = x >> 4, isv = (x >> 3) & 1, c = x & 7, r = sg.seq + j - sg.base - k0;
            if (r >= 0 && r < TK && k0 + r < sg.hi)
              *reinterpret_cast<uint4*>(st + isv * TK * 128 + r * 128 + ((c ^ (r & 7)) << 4)) =
                  *reinterpret_cast<const uint4*>((isv ? newv : newk) + j * 128 + ((c ^ (j & 7)) << 4));
          }
          fence_async_smem();
          bar_sync(8 + par, 256);  // the two warpgroups (heads) of this parity
        }
        fence_async_smem();  // cp.async (generic proxy) data -> wgmma (async proxy)
        float S[32];
        wg_fence();
        wg_qk(S, gdesc(qbase + 64 * h), gdesc(sa(st) + 64 * h), 0);
        wg_qk(S, gdesc(qbase + 64 * h + 32), gdesc(sa(st) + 64 * h + 32), 1);
        wg_commit();
        // V -> V^T in f16 (keys contiguous per dim: the K-major B operand of P.V); warp wi converts keys 16wi..+15
        {
          const int row = 16 * wi + r8 + ((mi >> 1) << 3);
          const uint32_t aV = sa(st + TK * 128) + row * 128;
#pragma unroll
          for (int cp = 0; cp < 2; cp++) {
            uint32_t r[4];  // (keys 0-7, dims 32cp+2g), (0-7, 32cp+16+2g), (8-15, 32cp+2g), (8-15, 32cp+16+2g)
            ldsm4t(aV + (((4 * h + 2 * cp + co) ^ (row & 7)) << 4), r[0], r[1], r[2], r[3]);
#pragma unroll
            for (int q = 0; q < 4; q++) {
              const int d = 32 * cp + 16 * (q & 1) + 2 * g8, chunk = 2 * wi + (q >> 1);
              const uint32_t x = __byte_perm(r[q], 0, 0x3120);
              *reinterpret_cast<uint32_t*>(vt + d * 128 + ((chunk ^ (d & 7)) << 4) + 4 * t4) = f8x2_h2(x);
              *reinterpret_cast<uint32_t*>(vt + (d + 1) * 128 + ((chunk ^ ((d + 1) & 7)) << 4) + 4 * t4) = f8x2_h2(x >> 16);
            }
          }
        }
        fence_async_smem();
        bar_sync(2 + wg, 128);
        wg_wait0();
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + s * 8);  // K read by the QK wgmma, V by ldmatrix: stage free
        if (++s == nst) { s = 0; ph ^= 1; }
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
          for (int e = 0; e < 4; e++) {
            float& x = S[4 * j + e];
            x *= qk;
            if (need) {
              const int key = k0 + 8 * j + 2 * t4 + (e & 1), pos = sg.base + key, tp = sg.seq + j0 + (e >> 1);
              if (key >= sg.hi || pos > tp || (W > 0 && pos <= tp - W)) x = -INFINITY;
            }
          }
#pragma unroll
        for (int r = 0; r < 2; r++) {
          float mx = -INFINITY;
#pragma unroll
          for (int j = 0; j < 8; j++) mx = fmaxf(mx, fmaxf(S[4 * j + 2 * r], S[4 * j + 2 * r + 1]));
          mx = fmaxf(mx, __shfl_xor_sync(FULLM, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(FULLM, mx, 2));
          const float mn = fmaxf(m[r], mx);
          if (mn > m[r]) {
            const float al = ex2(m[r] - mn);
            l[r] *= al;
#pragma unroll
            for (int j = 0; j < 8; j++) { O[4 * j + 2 * r] *= al; O[4 * j + 2 * r + 1] *= al; }
            m[r] = mn;
          }
          const float mu = m[r] == -INFINITY ? 0.f : m[r];
#pragma unroll
          for (int j = 0; j < 8; j++) {
            S[4 * j + 2 * r] = ex2(S[4 * j + 2 * r] - mu); S[4 * j + 2 * r + 1] = ex2(S[4 * j + 2 * r + 1] - mu);
            l[r] += S[4 * j + 2 * r] + S[4 * j + 2 * r + 1];
          }
        }
        wg_fence();
#pragma unroll
        for (int ks = 0; ks < 4; ks++)
          wg_pv(O, h2pack(S[8 * ks], S[8 * ks + 1]), h2pack(S[8 * ks + 2], S[8 * ks + 3]),
                h2pack(S[8 * ks + 4], S[8 * ks + 5]), h2pack(S[8 * ks + 6], S[8 * ks + 7]), gdesc(sa(vt) + 32 * ks));
        wg_commit();
        wg_wait0();
        it.next(w);
      } while (it.valid && it.s.us == sg.us);
      // ---- segment end: parity 1 posts (m, l, O) through smem, parity 0 combines and finishes the rows
#pragma unroll
      for (int r = 0; r < 2; r++) { l[r] += __shfl_xor_sync(FULLM, l[r], 1); l[r] += __shfl_xor_sync(FULLM, l[r], 2); }
      float* xo = reinterpret_cast<float*>(vts + 2 * h * 8192);  // 16 KB: [64 rows][64 dims] f32
      float* xm = scratch + h * 128;                               // m[64], l[64]
      bar_sync(6 + h, 256);  // both parities are done with the head's V^T tiles
      if (par == 1) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
          const int rl = 16 * wi + 8 * r + g8;
#pragma unroll
          for (int j = 0; j < 8; j++)
            *reinterpret_cast<float2*>(xo + rl * 64 + 8 * j + 2 * t4) = make_float2(O[4 * j + 2 * r], O[4 * j + 2 * r + 1]);
          if (t4 == 0) { xm[rl] = m[r]; xm[64 + rl] = l[r]; }
        }
      }
      bar_sync(6 + h, 256);
      const int g0 = (int)min((long long)Gp - 1, (((long long)sg.us + 1) * Gp - 1) / T);
      const int g1 = (int)min((long long)Gp - 1, (((long long)sg.us + sg.n) * Gp - 1) / T);
      const int c = g1 - g0 + 1;
      if (par == 0) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
          const int rl = 16 * wi + 8 * r + g8;
          const float m2 = xm[rl], l2 = xm[64 + rl];
          const float M = fmaxf(m[r], m2), Mu = M == -INFINITY ? 0.f : M;
          const float a1 = ex2(m[r] - Mu), a2 = ex2(m2 - Mu);
          const float lt = l[r] * a1 + l2 * a2;
          const float inv = lt > 0.f ? 1.f / lt : 0.f;
          float o[16];  // dims 8j + 2t, +1
#pragma unroll
          for (int j = 0; j < 8; j++) {
            const float2 x2 = *reinterpret_cast<const float2*>(xo + rl * 64 + 8 * j + 2 * t4);
            o[2 * j] = (O[4 * j + 2 * r] * a1 + x2.x * a2) * inv;
            o[2 * j + 1] = (O[4 * j + 2 * r + 1] * a1 + x2.y * a2) * inv;
          }
          const int rho = (j0 + r) * 16 + h * 8 + g8;
          if (c == 1) {
            float ss = 0.f;
#pragma unroll
            for (int d = 0; d < 16; d++) { o[d] *= vsc; ss += o[d] * o[d]; }
            ss += __shfl_xor_sync(FULLM, ss, 1); ss += __shfl_xor_sync(FULLM, ss, 2);
            const float rinv = rsqrtf(ss * (1.f / 64.f) + p.eps);
            const long long tok = (long long)sg.b * L + (rho >> 4);
#pragma unroll
            for (int j = 0; j < 8; j++) write_out<2>(p, tok, sg.hp * 16 + (rho & 15), 8 * j + 2 * t4, o + 2 * j, rinv);
          } else {
            const long long slot = (long long)u + g;
#pragma unroll
            for (int j = 0; j < 8; j++)
              __stcg(reinterpret_cast<float2*>(p.ws_o + (slot * R + rho) * 64 + 8 * j + 2 * t4), make_float2(o[2 * j], o[2 * j + 1]));
            if (t4 == 0) __stcg(p.ws_l + slot * R + rho, lt > 0.f ? Mu + __log2f(lt) : -INFINITY);
          }
        }
      }
      if (c > 1) publish<L, NCT>(p, sg, u, g, g0, c, vsc, scratch, tid);
    }
  }
}

template <int L>
void run(Params p, cudaStream_t stream) {
  const size_t smem = layout(L, p.nst, p.B).total;
  TORCH_CHECK(smem <= 227 * 1024, "r2 attn: shared memory config too large");
  TORCH_CHECK(p.npw >= 1 && p.npw <= Cfg<L>::MAXPW, "r2 attn: too many producer warps");
  static bool attr = false;  // set on the first (eager) call, before any graph capture
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(attn_kernel<L>, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024));
    attr = true;
  }
  // one CTA per SM (smem-bound) and grid <= SMs (the caller): every CTA is co-resident, as the mergers' spin needs
  attn_kernel<L><<<p.G, Cfg<L>::NCT + 32 * p.npw, smem, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace r2

int64_t launch(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
               torch::Tensor ks, torch::Tensor vs, torch::Tensor invf, torch::Tensor out, torch::Tensor ws_o,
               torch::Tensor ws_l, torch::Tensor cnt, torch::Tensor done, int64_t L, int64_t HKV, int64_t page,
               int64_t window, int64_t rope, int64_t G, int64_t nst, int64_t npw, int64_t dbg,
               double qk_scale, double eps) {
  r2::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.loc = reinterpret_cast<const long long*>(loc.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = reinterpret_cast<const int*>(pt.data_ptr());
  p.seq = reinterpret_cast<const int*>(seq.data_ptr());
  p.ks = reinterpret_cast<const float*>(ks.data_ptr());
  p.vs = reinterpret_cast<const float*>(vs.data_ptr());
  p.invf = reinterpret_cast<const float*>(invf.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws_o = reinterpret_cast<float*>(ws_o.data_ptr());
  p.ws_l = reinterpret_cast<float*>(ws_l.data_ptr());
  p.cnt = reinterpret_cast<int*>(cnt.data_ptr());
  p.done = reinterpret_cast<int*>(done.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.pt_stride = pt.stride(0);
  p.B = (int)seq.size(0);
  p.HKV = (int)HKV; p.page = (int)page; p.window = (int)window; p.rope = (int)rope;
  p.G = (int)G; p.nst = (int)nst; p.npw = (int)npw; p.dbg = (int)dbg;
  p.qk_scale = (float)qk_scale; p.eps = (float)eps;
  auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(L == 1 || L == 8, "r2 attn: q_len must be 1 or 8");
  if (L == 1) r2::run<1>(p, stream);
  else r2::run<8>(p, stream);
  return p.G;
}
'''

_CPP = """
int64_t launch(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
               torch::Tensor ks, torch::Tensor vs, torch::Tensor invf, torch::Tensor out, torch::Tensor ws_o,
               torch::Tensor ws_l, torch::Tensor cnt, torch::Tensor done, int64_t L, int64_t HKV, int64_t page,
               int64_t window, int64_t rope, int64_t G, int64_t nst, int64_t npw, int64_t dbg,
               double qk_scale, double eps);
"""
# wgmma needs the sm_90a target; build only that (the judge GPU is an H100/H200).
_ARCH = os.environ.get("TORCH_CUDA_ARCH_LIST")
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
try:
    _EXT = load_inline(name="r2_attn_v4", cpp_sources=_CPP, cuda_sources=_CU, functions=["launch"],
                       extra_cuda_cflags=["-O3", "-std=c++20"] + (["-Xptxas=-v"] if os.environ.get("R2_VERBOSE") else [])
                       + (["-lineinfo"] if os.environ.get("R2_LINEINFO") else []),
                       verbose=bool(os.environ.get("R2_VERBOSE")))
finally:
    if _ARCH is None:
        del os.environ["TORCH_CUDA_ARCH_LIST"]
    else:
        os.environ["TORCH_CUDA_ARCH_LIST"] = _ARCH


def _cuda(data, cfg, qkv, invf, st, conf):
    """The r2 CUDA kernel: decode or verify, full or sliding; returns bf16 [B, L, Hq*64]."""
    nst, min_keys, npw = conf[2:5]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, page, window = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"], cfg["window"]
    pt = data["page_table"]
    units = batch * (hkv // 2)
    per_unit = window + length - 1 if window else pt.shape[1] * page  # a shape-only bound on keys per unit
    grid = max(1, min(st["nsm"], -(-units * per_unit // min_keys)))
    assert (units + grid) * 16 * length * 64 <= st["o"].numel() and units <= MAX_GROUPS
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=qkv.device)
    _EXT.launch(qkv, data["cache_loc"], data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["k_scale"],
                data["v_scale"], invf, out, st["o"], st["l"], st["cnt2"], st["done2"], length, hkv, page, window,
                int(bool(cfg["rope_theta"])), grid, nst, npw, R2_DEBUG,
                cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS)
    return out


@triton.jit
def _rope_cs(pos, d, invf_ptr):
    """cos and signed sin of interleaved RoPE at integer positions pos for dims d (pairs 2i, 2i+1).
    The angle is the reference's fp32 pos * inv_freq; reduced mod 2*pi with an exact 8-bit C1 (fma) and
    a small C2, then the MUFU approximations (abs error ~1e-6 on [-pi, pi])."""
    ang = pos.to(tl.float32) * tl.load(invf_ptr + d // 2)
    k = libdevice.rint(ang * 0.15915494309189535)
    r = libdevice.fma(-k, 6.28125, ang)
    r = libdevice.fma(-k, 1.9353071795864769e-3, r)
    sn = tl.inline_asm_elementwise("sin.approx.f32 $0, $1;", "=r,r", [r], dtype=tl.float32, is_pure=True, pack=1)
    cs = tl.inline_asm_elementwise("cos.approx.f32 $0, $1;", "=r,r", [r], dtype=tl.float32, is_pure=True, pack=1)
    return cs, tl.where(d % 2 == 0, -sn, sn)


@triton.jit
def _norm_rows(ptr, d, mask, pos, invf_ptr, ROPE: tl.constexpr, FACTOR: tl.constexpr, EPS: tl.constexpr):
    """RMSNorm (x FACTOR) and RoPE of 64-wide head vectors: ptr [X, 1] points at each head's element 0,
    d [1, C] the column's dim (C = 64, or 128 for the block-diagonal layout with mask)."""
    x = tl.load(ptr + d, mask=mask, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / 64 + EPS)
    if ROPE:
        cs, sn = _rope_cs(pos, d, invf_ptr)
        xp = tl.load(ptr + (d ^ 1), mask=mask, other=0.0).to(tl.float32)
        x = x * cs + xp * sn
    return x * (inv * FACTOR)[:, None]


@triton.jit
def _new_kv(qkv_ptr, b, hp, seq, loc_ptr, invf_ptr, ks, vs, kc_ptr, vc_ptr, QKV_STRIDE: tl.constexpr,
            HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, ROPE: tl.constexpr, EPS: tl.constexpr):
    """Normalize (+RoPE) the block's new keys of the pair, store E4M3 k/v at cache_loc, then barrier."""
    x = tl.arange(0, 2 * L)
    j = x // 2
    h = x % 2
    d = tl.arange(0, 64)[None, :]
    tok = b * L + j
    ptr = qkv_ptr + tok[:, None] * QKV_STRIDE + HQ * 64 + (hp * 2 + h[:, None]) * 64
    k = _norm_rows(ptr, d, d < 64, (seq + j)[:, None], invf_ptr, ROPE, 1.0, EPS)
    v = tl.load(ptr + HKV * 64 + d).to(tl.float32)
    dst = tl.load(loc_ptr + tok)[:, None] * (HKV * 64) + (hp * 2 + h[:, None]) * 64 + d
    tl.store(kc_ptr + dst, (k / ks).to(kc_ptr.dtype.element_ty))
    tl.store(vc_ptr + dst, (v / vs).to(vc_ptr.dtype.element_ty))
    tl.debug_barrier()


@triton.jit
def _online(q, k, v, valid, m_i, l_i, acc, qk_scale):
    s = tl.dot(q, tl.trans(k.to(tl.float16))) * qk_scale
    s = tl.where(valid, s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.math.exp2(m_i - m_use)
    p = tl.math.exp2(s - m_use[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = tl.dot(p.to(tl.float16), v.to(tl.float16), acc * alpha[:, None])
    return m_new, l_i, acc


@triton.jit
def _finish(o, tok, head, d, vs, qkv_ptr, out_ptr, QKV_STRIDE: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
            EPS: tl.constexpr):
    """o [X, 64] attention rows of (token, query head) -> RMSNorm x sigmoid(gate) -> bf16 out."""
    o = o * vs
    o = o * tl.rsqrt(tl.sum(o * o, 1) / 64 + EPS)[:, None]
    gate = tl.load(qkv_ptr + tok[:, None] * QKV_STRIDE + (HQ + 2 * HKV) * 64 + head[:, None] * 64 + d[None, :])
    o = o / (1.0 + tl.math.exp2(gate.to(tl.float32) * -1.4426950408889634))
    tl.store(out_ptr + tok[:, None] * (HQ * 64) + head[:, None] * 64 + d[None, :], o.to(tl.bfloat16))


@triton.jit
def _publish(m_i, l_i, acc, q, d, slot, ws_o, ws_l, RT: tl.constexpr):
    seen = l_i > 0
    lse = tl.where(seen, m_i + tl.log2(tl.where(seen, l_i, 1.0)), float("-inf"))
    tl.store(ws_o + (slot * RT + q[:, None]) * 64 + d[None, :], acc / tl.where(seen, l_i, 1.0)[:, None],
             cache_modifier=".cg")
    tl.store(ws_l + slot * RT + q, lse, cache_modifier=".cg")


@triton.jit
def _merge(ws_o, ws_l, base, count, NP: tl.constexpr, NSC: tl.constexpr, RT: tl.constexpr):
    """Merge `count` partials at slots base.. (normalized o [RT, 64], lse [RT]) in slot order with vectorized
    loads; returns the merged normalized o and its lse (-inf, o = 0 if every partial was empty)."""
    q = tl.arange(0, RT)
    d = tl.arange(0, 64)
    sl = tl.arange(0, NP)
    lse = tl.load(ws_l + (base + sl[:, None]) * RT + q[None, :], mask=sl[:, None] < count, other=float("-inf"),
                  cache_modifier=".cg")
    mx = tl.max(lse, 0)
    mx = tl.where(mx == float("-inf"), 0.0, mx)
    den = tl.sum(tl.math.exp2(lse - mx[None, :]), 0)
    acc = tl.zeros([RT, 64], tl.float32)
    for c0 in tl.static_range(0, NP, NSC):
        sc = c0 + tl.arange(0, NSC)
        ok = sc < count
        ls = tl.load(ws_l + (base + sc[:, None]) * RT + q[None, :], mask=ok[:, None], other=float("-inf"),
                     cache_modifier=".cg")
        o = tl.load(ws_o + ((base + sc[:, None, None]) * RT + q[None, :, None]) * 64 + d[None, None, :],
                    mask=ok[:, None, None], other=0.0, cache_modifier=".cg")
        acc += tl.sum(o * tl.math.exp2(ls - mx[None, :])[:, :, None], 0)
    seen = den > 0
    return acc / tl.where(seen, den, 1.0)[:, None], tl.where(seen, mx + tl.log2(tl.where(seen, den, 1.0)),
                                                              float("-inf"))


@triton.jit
def _attn(qkv_ptr, loc_ptr, invf_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, ks_ptr, vs_ptr, ws_o, ws_l, cnt_ptr,
          ws_o2, ws_l2, cnt1_ptr, out_ptr, PT_STRIDE, QKV_STRIDE: tl.constexpr, HQ: tl.constexpr,
          HKV: tl.constexpr, L: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr, ROPE: tl.constexpr,
          NS: tl.constexpr, GS: tl.constexpr, NG: tl.constexpr, GSP: tl.constexpr, NGP: tl.constexpr,
          NSC: tl.constexpr, BLOCK_N: tl.constexpr, STAGES: tl.constexpr, SCALE: tl.constexpr,
          QK_FACTOR: tl.constexpr, EPS: tl.constexpr):
    """One program per (split, KV-head pair, token): decode, or one token of a sliding verify block."""
    sid = tl.program_id(0)
    hp = tl.program_id(1)
    r = tl.program_id(2)  # token: request b = r // L, block position j = r % L
    b = r // L
    KVROW: tl.constexpr = HKV * 64
    seqb = tl.load(seq_ptr + b)
    seq = seqb + r % L  # this token's position
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)
    if WINDOW > 0:
        start = tl.maximum(seq - WINDOW + 1, 0)
    else:
        start = seq * 0
    # old keys [start, seq) split evenly; the last split also takes the new key at seq
    chunk = tl.cdiv(tl.cdiv(seqb - start, NS), BLOCK_N) * BLOCK_N
    lo = tl.minimum(start + sid * chunk, seqb)
    hi = tl.minimum(seqb, lo + chunk)
    if sid == NS - 1:
        _new_kv(qkv_ptr, b, hp, seqb, loc_ptr, invf_ptr, ks, vs, kc_ptr, vc_ptr, QKV_STRIDE, HQ, HKV, L, ROPE, EPS)
        hi = seq + 1
    qk_scale = SCALE * ks
    pt_row = pt_ptr + b * PT_STRIDE
    d = tl.arange(0, 64)
    g = tl.arange(0, 16)
    c = tl.arange(0, 128)
    diag = (g[:, None] // 8) == (c[None, :] // 64)
    qp = qkv_ptr + r * QKV_STRIDE + (hp * 16 + g[:, None]) * 64
    q = _norm_rows(qp, (c % 64)[None, :], diag, seq, invf_ptr, ROPE, QK_FACTOR, EPS).to(tl.float16)
    m_i = tl.full([16], float("-inf"), tl.float32)
    l_i = tl.zeros([16], tl.float32)
    acc = tl.zeros([16, 128], tl.float32)
    for t0 in tl.range(lo, hi, BLOCK_N, num_stages=STAGES):
        t = t0 + tl.arange(0, BLOCK_N)
        tm = t < hi
        if PAGE == 1:
            row = tl.load(pt_row + t, mask=tm, other=0).to(tl.int64)
        else:
            row = tl.load(pt_row + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + t % PAGE
        offs = row[:, None] * KVROW + hp * 128 + c[None, :]
        k = tl.load(kc_ptr + offs, mask=tm[:, None], other=0.0, cache_modifier=".cg")
        v = tl.load(vc_ptr + offs, mask=tm[:, None], other=0.0, cache_modifier=".cg")
        valid = tm[None, :]
        if WINDOW > 0:
            valid = valid & (t[None, :] > seq - WINDOW)
        m_i, l_i, acc = _online(q, k, v, valid, m_i, l_i, acc, qk_scale)
    o = tl.sum(tl.reshape(tl.where(diag, acc, 0.0), (16, 2, 64)), 1)
    if NS == 1:
        _finish(o / l_i[:, None], r + g * 0, hp * 16 + g, d, vs, qkv_ptr, out_ptr, QKV_STRIDE, HQ, HKV, EPS)
    else:
        grp = r * (HKV // 2) + hp
        _publish(m_i, l_i, o, g, d, grp * NS + sid, ws_o, ws_l, 16)
        tl.debug_barrier()
        if NG == 1:
            done = tl.atomic_add(cnt_ptr + grp, 1, sem="acq_rel", scope="gpu")
            if done == NS - 1:
                o, lse = _merge(ws_o, ws_l, grp * NS, NS, GSP, NSC, 16)
                _finish(o, r + g * 0, hp * 16 + g, d, vs, qkv_ptr, out_ptr, QKV_STRIDE, HQ, HKV, EPS)
                tl.atomic_xchg(cnt_ptr + grp, 0, sem="relaxed", scope="gpu")
        else:
            gi = sid // GS
            gslot = grp * NG + gi
            gcount = tl.minimum(NS - gi * GS, GS)
            done = tl.atomic_add(cnt1_ptr + gslot, 1, sem="acq_rel", scope="gpu")
            if done == gcount - 1:
                o, lse = _merge(ws_o, ws_l, grp * NS + gi * GS, gcount, GSP, NSC, 16)
                tl.atomic_xchg(cnt1_ptr + gslot, 0, sem="relaxed", scope="gpu")
                tl.store(ws_o2 + (gslot * 16 + g[:, None]) * 64 + d[None, :], o, cache_modifier=".cg")
                tl.store(ws_l2 + gslot * 16 + g, lse, cache_modifier=".cg")
                tl.debug_barrier()
                done2 = tl.atomic_add(cnt_ptr + grp, 1, sem="acq_rel", scope="gpu")
                if done2 == NG - 1:
                    o, lse = _merge(ws_o2, ws_l2, grp * NG, NG, NGP, NSC, 16)
                    _finish(o, r + g * 0, hp * 16 + g, d, vs, qkv_ptr, out_ptr, QKV_STRIDE, HQ, HKV, EPS)
                    tl.atomic_xchg(cnt_ptr + grp, 0, sem="relaxed", scope="gpu")


@triton.jit
def _prologue(qkv_ptr, loc_ptr, invf_ptr, seq_ptr, ks_ptr, vs_ptr, kc_ptr, vc_ptr, q8_ptr,
              QKV_STRIDE: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, ROPE: tl.constexpr,
              EPS: tl.constexpr):
    """Verify block: one program per (request, KV-head pair). E4M3 normalized (+RoPE) queries for FA3
    (x 5.473 is folded into FA3's softmax scale, as SGLang does), E4M3 k/v stored at cache_loc."""
    b = tl.program_id(0)
    hp = tl.program_id(1)
    seq = tl.load(seq_ptr + b)
    _new_kv(qkv_ptr, b, hp, seq, loc_ptr, invf_ptr, tl.load(ks_ptr), tl.load(vs_ptr), kc_ptr, vc_ptr, QKV_STRIDE,
            HQ, HKV, L, ROPE, EPS)
    x = tl.arange(0, 16 * L)
    tok = b * L + x // 16
    head = hp * 16 + x % 16
    d = tl.arange(0, 64)
    q = _norm_rows(qkv_ptr + tok[:, None] * QKV_STRIDE + head[:, None] * 64, d[None, :], d[None, :] < 64,
                   (seq + x // 16)[:, None], invf_ptr, ROPE, 1.0, EPS)
    tl.store(q8_ptr + (tok[:, None] * HQ + head[:, None]) * 64 + d[None, :], q.to(q8_ptr.dtype.element_ty))


@triton.jit
def _epilogue(o_ptr, qkv_ptr, vs_ptr, out_ptr, QKV_STRIDE: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
              EPS: tl.constexpr):
    """RMSNorm x sigmoid(gate) of FA3's bf16 output, one program per token."""
    t = tl.program_id(0)
    head = tl.arange(0, HQ)
    d = tl.arange(0, 64)
    o = tl.load(o_ptr + (t * HQ + head[:, None]) * 64 + d[None, :]).to(tl.float32)
    _finish(o, t + head * 0, head, d, 1.0, qkv_ptr, out_ptr, QKV_STRIDE, HQ, HKV, EPS)


def _plan(batch, pairs, window, max_keys):
    """Decode: (splits per (request, pair), block keys, stages, warps, merge group), from shapes only."""
    block, stages, target, warps, max_ns, group = SLIDING if window else FULL_SMALL if batch <= 2 else FULL_BIG
    keys = min(window, max_keys) if window else max_keys
    ns = min(triton.cdiv(target, batch * pairs), triton.cdiv(keys, 2 * block), max_ns)
    return max(1, ns), block, stages, warps, group


def _verify(data, cfg, qkv, invf, st):
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    tokens = batch * length
    q8 = torch.empty((tokens, hq, 64), dtype=torch.float8_e4m3fn, device=qkv.device)
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    _prologue[(batch, hkv // 2)](
        qkv, data["cache_loc"], invf, data["seq_lens"], data["k_scale"], data["v_scale"], k_cache, v_cache, q8,
        QKV_STRIDE=qkv.stride(0), HQ=hq, HKV=hkv, L=length, ROPE=bool(cfg["rope_theta"]), EPS=RMS_EPS,
        num_warps=4)
    window = cfg["window"]
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    o = flash_attn_with_kvcache(
        q=q8, k_cache=k_cache, v_cache=v_cache, page_table=data["page_table"], cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length, softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True, window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"], num_splits=VERIFY_SPLITS["sliding" if window else "full"],
        **descale)
    if isinstance(o, tuple):
        o = o[0]
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=qkv.device)
    _epilogue[(tokens,)](o, qkv, data["v_scale"], out, QKV_STRIDE=qkv.stride(0), HQ=hq, HKV=hkv, EPS=RMS_EPS,
                         num_warps=4)
    return out


def kernel_fn(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    assert d == 64 and hq == 8 * hkv and hkv % 2 == 0
    qkv = data["qkv"].reshape(batch * length, -1)
    dev = qkv.device
    st = _state(dev)
    window, theta = cfg["window"], cfg["rope_theta"]
    invf = _inv_freq(st, theta, dev) if theta else st["cnt"]
    if length == 1:
        if CUDA_DEC[1 if window else 0]:
            return _cuda(data, cfg, qkv, invf, st, CUDA_DEC)
    elif not (window and batch <= TOKEN_VERIFY_MAX_BATCH):
        if length == 8 and CUDA_VER[1 if window else 0]:
            return _cuda(data, cfg, qkv, invf, st, CUDA_VER)
        return _verify(data, cfg, qkv, invf, st)
    pairs = hkv // 2
    pt = data["page_table"]
    tokens = batch * length
    ns, block, stages, warps, group = _plan(tokens, pairs, window, pt.shape[1] * page)
    gs = min(group, ns)
    ng = triton.cdiv(ns, gs)
    assert tokens * pairs * ns * 16 * 64 <= WS_FLOATS and tokens * pairs * ng <= MAX_GROUPS * 16
    gsp = triton.next_power_of_2(gs)
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=dev)
    _attn[(ns, pairs, tokens)](
        qkv, data["cache_loc"], invf, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["k_scale"],
        data["v_scale"], st["o"], st["l"], st["cnt"], st["o2"], st["l2"], st["cnt1"], out, pt.stride(0),
        QKV_STRIDE=qkv.stride(0), HQ=hq, HKV=hkv, L=length, PAGE=page, WINDOW=window, ROPE=bool(theta), NS=ns,
        GS=gs, NG=ng, GSP=gsp, NGP=triton.next_power_of_2(ng), NSC=min(gsp, 16), BLOCK_N=block, STAGES=stages,
        SCALE=cfg["sm_scale"] * LOG2E, QK_FACTOR=cfg["qk_scale_factor"], EPS=RMS_EPS, num_warps=warps)
    return out
