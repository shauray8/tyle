# okc: problem=muse_attention_decode
"""coord_verify_v2 = AttnAgent's v4 with FA3 + epilogue replaced by a native FP8 verify kernel (_verify_attn) that
also applies RMSNorm x sigmoid(gate) in its merge: verify is 2 launches (prologue, attention) instead of 3 + FA3's.
v4: decode (q_len 1) as one fused Triton launch; verify (q_len 8) as Triton prologue + attention + Triton epilogue.

Decode, grid (split, KV-head pair, request). Each program:
  1. recomputes its pair's queries from qkv: RMSNorm, x 5.473, RoPE on sliding layers (cos/sin after an
     exact two-constant 2*pi reduction of the reference's fp32 angle, then sin/cos.approx), as a
     block-diagonal Q [16, 128]: row g (query head hp*16+g) is nonzero only in KV head g // 8's columns;
  2. old keys [window start, seq_len) are split evenly over the NS programs; the last one also owns the
     new key: it normalizes/RoPEs it, stores E4M3 k/v at cache_loc, barriers, and reads it back as an
     ordinary row (no other program reads rows >= seq_len);
  3. streams 128 B cache rows (both KV heads of the pair) through the page table; S = Q K_rowᵀ is exact
     per head; online softmax (exp2), fp16 MMA operands (K/V upconverted from E4M3), fp32 accumulation;
  4. writes a normalized partial + log-sum-exp; a self-resetting counter elects the last program per
     (request, pair), which merges all splits with vectorized loads and applies RMSNorm x sigmoid(gate).
Verify: _prologue (q/k norm, RoPE, E4M3 q, E4M3 k/v stored at cache_loc) -> SGLang's FA3 kernel on the
paged cache (as the baseline calls it) -> _epilogue (RMSNorm x sigmoid(gate)). 5 graph nodes vs SGLang's 8.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

LOG2E = 1.4426950408889634
RMS_EPS = 1e-5
WS_FLOATS = 16 << 20       # fp32 partial outputs (64 MiB)
MAX_GROUPS = 1 << 16       # counters, one per (request, KV-head pair)
# decode: (block keys, pipeline stages, target programs, warps, max splits) per layer kind
TUNE = {"sliding": (64, 3, 160, 4, 64), "full": (64, 3, 264, 4, 64)}
_STATE = {}


def _state(device):
    st = _STATE.get(device)
    if st is None:
        st = _STATE[device] = {
            "o": torch.empty(WS_FLOATS, dtype=torch.float32, device=device),
            "l": torch.empty(WS_FLOATS // 64, dtype=torch.float32, device=device),
            "cnt": torch.zeros(MAX_GROUPS, dtype=torch.int32, device=device),
            "invf": {},
        }
    return st


def _inv_freq(st, theta, device):
    f = st["invf"].get(theta)
    if f is None:  # the same expression as the reference's RoPE
        f = st["invf"][theta] = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
    return f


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
def _merge_finish(grp, b, hp, ws_o, ws_l, vs, qkv_ptr, out_ptr, QKV_STRIDE: tl.constexpr, HQ: tl.constexpr,
                  HKV: tl.constexpr, L: tl.constexpr, NS: tl.constexpr, NSP: tl.constexpr, NSC: tl.constexpr,
                  EPS: tl.constexpr):
    """Merge the NS partials of all 16*L rows of (request, pair) in split order, then finish."""
    RT: tl.constexpr = 16 * L
    RH: tl.constexpr = 8 * L
    q = tl.arange(0, RT)
    d = tl.arange(0, 64)
    sl = tl.arange(0, NSP)
    lse = tl.load(ws_l + (grp * NS + sl[:, None]) * RT + q[None, :], mask=sl[:, None] < NS, other=float("-inf"),
                  cache_modifier=".cg")
    mx = tl.max(lse, 0)
    den = tl.sum(tl.math.exp2(lse - mx[None, :]), 0)
    acc = tl.zeros([RT, 64], tl.float32)
    for c0 in tl.static_range(0, NSP, NSC):
        sc = c0 + tl.arange(0, NSC)
        ok = sc < NS
        ls = tl.load(ws_l + (grp * NS + sc[:, None]) * RT + q[None, :], mask=ok[:, None], other=float("-inf"),
                     cache_modifier=".cg")
        w = tl.math.exp2(ls - mx[None, :])
        o = tl.load(ws_o + ((grp * NS + sc[:, None, None]) * RT + q[None, :, None]) * 64 + d[None, None, :],
                    mask=ok[:, None, None], other=0.0, cache_modifier=".cg")
        acc += tl.sum(o * w[:, :, None], 0)
    h = q // RH
    j = (q % RH) // 8
    _finish(acc / den[:, None], b * L + j, hp * 16 + h * 8 + q % 8, d, vs, qkv_ptr, out_ptr, QKV_STRIDE, HQ, HKV,
            EPS)


@triton.jit
def _attn(qkv_ptr, loc_ptr, invf_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, ks_ptr, vs_ptr, ws_o, ws_l, cnt_ptr,
          out_ptr, PT_STRIDE, QKV_STRIDE: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, PAGE: tl.constexpr,
          WINDOW: tl.constexpr, ROPE: tl.constexpr, NS: tl.constexpr, NSP: tl.constexpr, NSC: tl.constexpr,
          BLOCK_N: tl.constexpr, STAGES: tl.constexpr, SCALE: tl.constexpr, QK_FACTOR: tl.constexpr,
          EPS: tl.constexpr):
    """Decode step (q_len 1): one program per (split, KV-head pair, request)."""
    sid = tl.program_id(0)
    hp = tl.program_id(1)
    b = tl.program_id(2)
    KVROW: tl.constexpr = HKV * 64
    seq = tl.load(seq_ptr + b)
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)
    if WINDOW > 0:
        start = tl.maximum(seq - WINDOW + 1, 0)
    else:
        start = seq * 0
    # old keys [start, seq) split evenly; the last split also takes the new key at seq
    chunk = tl.cdiv(tl.cdiv(seq - start, NS), BLOCK_N) * BLOCK_N
    lo = tl.minimum(start + sid * chunk, seq)
    hi = tl.minimum(seq, lo + chunk)
    if sid == NS - 1:
        _new_kv(qkv_ptr, b, hp, seq, loc_ptr, invf_ptr, ks, vs, kc_ptr, vc_ptr, QKV_STRIDE, HQ, HKV, 1, ROPE, EPS)
        hi = seq + 1
    qk_scale = SCALE * ks
    pt_row = pt_ptr + b * PT_STRIDE
    d = tl.arange(0, 64)
    g = tl.arange(0, 16)
    c = tl.arange(0, 128)
    diag = (g[:, None] // 8) == (c[None, :] // 64)
    qp = qkv_ptr + b * QKV_STRIDE + (hp * 16 + g[:, None]) * 64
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
        _finish(o / l_i[:, None], b + g * 0, hp * 16 + g, d, vs, qkv_ptr, out_ptr, QKV_STRIDE, HQ, HKV, EPS)
    else:
        grp = b * (HKV // 2) + hp
        _publish(m_i, l_i, o, g, d, grp * NS + sid, ws_o, ws_l, 16)
        tl.debug_barrier()
        done = tl.atomic_add(cnt_ptr + grp, 1, sem="acq_rel", scope="gpu")
        if done == NS - 1:
            _merge_finish(grp, b, hp, ws_o, ws_l, vs, qkv_ptr, out_ptr, QKV_STRIDE, HQ, HKV, 1, NS, NSP, NSC, EPS)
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


# Native verify attention: (block keys, pipeline stages, target programs, warps, max splits, P·V in FP16).
VERIFY_TUNE = (128, 2, 1056, 4, 64, 0)


@triton.jit
def _norm_gate(o, tok, head, d, qkv_ptr, QKV_STRIDE: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
               EPS: tl.constexpr):
    """Per-head RMSNorm(o) x sigmoid(gate) (the epilogue), rows = (token, query head)."""
    o = o * tl.rsqrt(tl.sum(o * o, 1) / 64 + EPS)[:, None]
    gate = tl.load(qkv_ptr + tok[:, None] * QKV_STRIDE + (HQ + 2 * HKV) * 64 + head[:, None] * 64 + d[None, :])
    return o * tl.sigmoid(gate.to(tl.float32))


@triton.jit
def _verify_attn(q8_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, ks_ptr, vs_ptr, out_ptr, qkv_ptr, ws_o, ws_ml, cnt_ptr,
                 PT_STRIDE, SCALE, WINDOW: tl.constexpr, PAGE: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                 L: tl.constexpr, NS: tl.constexpr, BLOCK_N: tl.constexpr, STAGES: tl.constexpr,
                 QKV_STRIDE: tl.constexpr, EPS: tl.constexpr, PV_FP16: tl.constexpr):
    """Verify block, program (split s, KV head h, request b). Its 64 query rows (L tokens x 8 heads of the
    group) are exactly one M=64 MMA tile. S = Q8 K8ᵀ and O += (256 P)8 V8 run as FP8 MMAs (no FP8->FP16
    conversion), fp32 accumulation; causal + window masks per row; the last program of (b, h) merges the
    NS split partials (log-sum-exp) and writes o bf16 [T, HQ, 64] for the epilogue."""
    s = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    G: tl.constexpr = HQ // HKV
    M: tl.constexpr = L * G
    r = tl.arange(0, M)
    j = r // G
    d = tl.arange(0, 64)
    qrow = (b * L + j) * HQ + h * G + r % G
    q = tl.load(q8_ptr + qrow[:, None] * 64 + d[None, :])
    seq = tl.load(seq_ptr + b)
    pos = seq + j
    hi = seq + L
    lo = hi * 0
    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW + 1, 0)
    chunk = tl.cdiv(tl.cdiv(hi - lo, NS), BLOCK_N) * BLOCK_N
    start = lo + s * chunk
    end = tl.minimum(start + chunk, hi)
    qk_scale = SCALE * tl.load(ks_ptr)
    m_i = tl.full([M], -1.0e30, tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, 64], tl.float32)
    for t0 in tl.range(start, end, BLOCK_N, num_stages=STAGES):
        t = t0 + tl.arange(0, BLOCK_N)
        tv = t < end
        page = tl.load(pt_ptr + b * PT_STRIDE + t // PAGE, mask=tv, other=0)
        off = ((page * PAGE + t % PAGE)[:, None] * HKV + h) * 64 + d[None, :]
        k = tl.load(kc_ptr + off, mask=tv[:, None], other=0.0)
        v = tl.load(vc_ptr + off, mask=tv[:, None], other=0.0)
        sc = tl.dot(q, tl.trans(k)) * qk_scale
        valid = tv[None, :] & (t[None, :] <= pos[:, None])
        if WINDOW > 0:
            valid = valid & (t[None, :] > pos[:, None] - WINDOW)
        sc = tl.where(valid, sc, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.where(valid, tl.exp2(sc - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        if PV_FP16:
            acc = tl.dot(p.to(tl.float16), v.to(tl.float16), acc * alpha[:, None])
        else:
            acc = tl.dot((p * 256.0).to(tl.float8e4nv), v, acc * alpha[:, None])
        m_i = m_new
    out_scale = tl.load(vs_ptr) / (1.0 if PV_FP16 else 256.0)
    if NS == 1:
        o = _norm_gate(acc * (out_scale / l_i)[:, None], b * L + j, h * G + r % G, d, qkv_ptr, QKV_STRIDE, HQ,
                       HKV, EPS)
        tl.store(out_ptr + qrow[:, None] * 64 + d[None, :], o.to(tl.bfloat16))
    else:
        grp = b * HKV + h
        slot = grp * NS + s
        tl.store(ws_o + slot * M * 64 + r[:, None] * 64 + d[None, :], acc, cache_modifier=".cg")
        tl.store(ws_ml + slot * 2 * M + r, m_i, cache_modifier=".cg")
        tl.store(ws_ml + slot * 2 * M + M + r, l_i, cache_modifier=".cg")
        tl.debug_barrier()
        done = tl.atomic_add(cnt_ptr + grp, 1, sem="acq_rel", scope="gpu")
        if done == NS - 1:
            sl = grp * NS + tl.arange(0, NS)
            RB: tl.constexpr = 16
            for rb in tl.static_range(M // RB):
                rr = rb * RB + tl.arange(0, RB)
                ms = tl.load(ws_ml + sl[:, None] * 2 * M + rr[None, :], cache_modifier=".cg")
                ls = tl.load(ws_ml + sl[:, None] * 2 * M + M + rr[None, :], cache_modifier=".cg")
                mx = tl.max(ms, 0)
                w = tl.exp2(ms - mx[None, :])
                lt = tl.sum(ls * w, 0)
                os = tl.load(ws_o + sl[:, None, None] * M * 64 + rr[None, :, None] * 64 + d[None, None, :],
                             cache_modifier=".cg")
                o = tl.sum(os * w[:, :, None], 0) * (out_scale / lt)[:, None]
                o = _norm_gate(o, b * L + rr // G, h * G + rr % G, d, qkv_ptr, QKV_STRIDE, HQ, HKV, EPS)
                orow = (b * L + rr // G) * HQ + h * G + rr % G
                tl.store(out_ptr + orow[:, None] * 64 + d[None, :], o.to(tl.bfloat16))
            tl.atomic_xchg(cnt_ptr + grp, 0, sem="relaxed", scope="gpu")


def _verify_native(data, cfg, q8, qkv, out):
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, window, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["window"], cfg["page_size"]
    pt = data["page_table"]
    st = _vstate(q8.device)
    block, stages, target, warps, max_ns, pv16 = VERIFY_TUNE
    max_keys = pt.shape[1] * page
    keys = min(window + length, max_keys) if window else max_keys
    ns = 1
    while ns * 2 * batch * hkv <= target and ns * 2 <= max_ns and keys // (ns * 2) >= block:
        ns *= 2
    assert batch * hkv * ns * length * 8 * 64 <= st["o"].numel() and batch * hkv <= st["cnt"].numel()
    _verify_attn[(ns, hkv, batch)](
        q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["k_scale"], data["v_scale"], out, qkv,
        st["o"], st["ml"], st["cnt"], pt.stride(0), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E,
        WINDOW=window, PAGE=page, HQ=hq, HKV=hkv, L=length, NS=ns, BLOCK_N=block, STAGES=stages,
        QKV_STRIDE=qkv.stride(0), EPS=RMS_EPS, PV_FP16=bool(pv16), num_warps=warps)


_VSTATE = {}


def _vstate(device):
    st = _VSTATE.get(device)
    if st is None:
        st = _VSTATE[device] = {"o": torch.empty(32 << 20, dtype=torch.float32, device=device),
                                "ml": torch.empty(1 << 20, dtype=torch.float32, device=device),
                                "cnt": torch.zeros(1 << 16, dtype=torch.int32, device=device)}
    return st


def _plan(batch, pairs, window, max_keys):
    """Decode: (splits per (request, pair), block keys, stages, warps), from shapes only."""
    block, stages, target, warps, max_ns = TUNE["sliding" if window else "full"]
    keys = min(window, max_keys) if window else max_keys
    ns = min(triton.cdiv(target, batch * pairs), triton.cdiv(keys, 2 * block), max_ns)
    return max(1, ns), block, stages, warps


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
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=qkv.device)
    _verify_native(data, cfg, q8, qkv, out)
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
    if length != 1:
        return _verify(data, cfg, qkv, invf, st)
    pairs = hkv // 2
    pt = data["page_table"]
    ns, block, stages, warps = _plan(batch, pairs, window, pt.shape[1] * page)
    assert batch * pairs * ns * 16 * 64 <= WS_FLOATS and batch * pairs <= MAX_GROUPS
    nsp = triton.next_power_of_2(ns)
    out = torch.empty((batch, 1, hq * 64), dtype=torch.bfloat16, device=dev)
    _attn[(ns, pairs, batch)](
        qkv, data["cache_loc"], invf, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["k_scale"],
        data["v_scale"], st["o"], st["l"], st["cnt"], out, pt.stride(0),
        QKV_STRIDE=qkv.stride(0), HQ=hq, HKV=hkv, PAGE=page, WINDOW=window, ROPE=bool(theta), NS=ns, NSP=nsp,
        NSC=min(nsp, 16), BLOCK_N=block, STAGES=stages, SCALE=cfg["sm_scale"] * LOG2E,
        QK_FACTOR=cfg["qk_scale_factor"], EPS=RMS_EPS, num_warps=warps)
    return out
