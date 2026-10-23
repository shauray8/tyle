# okc: problem=muse_attention_decode
"""v3: one Triton launch per call (prologue + split-KV attention + merge + norm x gate).

Grid (split, KV-head pair, request). Each program:
  1. recomputes its pair's queries from qkv: RMSNorm, x 5.473, RoPE on sliding layers (cos/sin after an
     exact two-constant 2*pi reduction of the reference's fp32 angle, then sin/cos.approx);
  2. old keys [window start, seq_len) are split evenly over the NS programs; the last one also owns the
     L new keys: it normalizes/RoPEs them, stores E4M3 k/v at cache_loc, barriers, and reads them back as
     ordinary rows (no other program reads rows >= seq_len);
  3. streams 128 B cache rows (both KV heads of the pair) through the page table; online softmax (exp2),
     fp16 MMA operands (K/V upconverted from E4M3), fp32 accumulation;
       decode (L=1): the pair's 16 query heads as a block-diagonal Q [16, 128] (one M=16 MMA tile);
       verify (L=8): per KV head, its 8 heads x 8 tokens = 64 rows against the head's 64 B half-row;
  4. writes a normalized partial + log-sum-exp; a self-resetting counter elects the last program per
     (request, pair), which merges all splits with vectorized loads and applies RMSNorm x sigmoid(gate).
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

LOG2E = 1.4426950408889634
RMS_EPS = 1e-5
WS_FLOATS = 16 << 20       # fp32 partial outputs (64 MiB)
MAX_GROUPS = 1 << 16       # counters, one per (request, KV-head pair)
# (block keys, pipeline stages, target programs, warps, max splits) per (q_len, layer kind)
TUNE = {(1, "sliding"): (64, 3, 160, 4, 64), (1, "full"): (64, 3, 264, 4, 64),
        (8, "sliding"): (64, 3, 160, 8, 32), (8, "full"): (64, 3, 264, 8, 32)}
VERIFY_FP8_QK = False  # verify: Q rounded to E4M3 (as FA3 does) and QK^T on FP8 wgmma straight from the cache tile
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
    if q.dtype == tl.float8e4nv:
        s = tl.dot(q, tl.trans(k)) * qk_scale
    else:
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
          out_ptr, PT_STRIDE, QKV_STRIDE: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr,
          PAGE: tl.constexpr, WINDOW: tl.constexpr, ROPE: tl.constexpr, NS: tl.constexpr, NSP: tl.constexpr,
          NSC: tl.constexpr,
          BLOCK_N: tl.constexpr, STAGES: tl.constexpr, SCALE: tl.constexpr, QK_FACTOR: tl.constexpr,
          FP8_QK: tl.constexpr, EPS: tl.constexpr):
    sid = tl.program_id(0)
    hp = tl.program_id(1)
    b = tl.program_id(2)
    RT: tl.constexpr = 16 * L
    RH: tl.constexpr = 8 * L
    KVROW: tl.constexpr = HKV * 64
    seq = tl.load(seq_ptr + b)
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)
    end = seq + L
    if WINDOW > 0:
        start = tl.maximum(seq - WINDOW + 1, 0)
    else:
        start = seq * 0
    # old keys [start, seq) split evenly; the last split also takes the L new keys [seq, end)
    chunk = tl.cdiv(tl.cdiv(seq - start, NS), BLOCK_N) * BLOCK_N
    lo = tl.minimum(start + sid * chunk, seq)
    hi = tl.minimum(seq, lo + chunk)
    if sid == NS - 1:
        _new_kv(qkv_ptr, b, hp, seq, loc_ptr, invf_ptr, ks, vs, kc_ptr, vc_ptr, QKV_STRIDE, HQ, HKV, L, ROPE, EPS)
        hi = end
    qk_scale = SCALE * ks
    pt_row = pt_ptr + b * PT_STRIDE
    d = tl.arange(0, 64)
    grp = b * (HKV // 2) + hp
    slot = grp * NS + sid
    if L == 1:
        # block-diagonal: row g (query head hp*16+g) uses KV head g // 8, columns (g // 8)*64 ..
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
            valid = tm[None, :] & (t[None, :] <= seq)
            if WINDOW > 0:
                valid = valid & (t[None, :] > seq - WINDOW)
            m_i, l_i, acc = _online(q, k, v, valid, m_i, l_i, acc, qk_scale)
        o = tl.sum(tl.reshape(tl.where(diag, acc, 0.0), (16, 2, 64)), 1)
        if NS == 1:
            _finish(o / l_i[:, None], b + g * 0, hp * 16 + g, d, vs, qkv_ptr, out_ptr, QKV_STRIDE, HQ, HKV, EPS)
        else:
            _publish(m_i, l_i, o, g, d, slot, ws_o, ws_l, RT)
    else:
        # per KV head h: rows (token j, head h*8 + gi) = j*8 + gi
        x = tl.arange(0, RH)
        j = x // 8
        gi = x % 8
        pr = seq + j
        tok = b * L + j
        qp0 = qkv_ptr + tok[:, None] * QKV_STRIDE + (hp * 16 + gi[:, None]) * 64
        if FP8_QK:  # E4M3 rounds the normalized query, before qk_scale_factor (as the reference's FP8 variant)
            q0 = _norm_rows(qp0, d[None, :], d[None, :] < 64, pr[:, None], invf_ptr, ROPE, 1.0, EPS)
            q1 = _norm_rows(qp0 + 512, d[None, :], d[None, :] < 64, pr[:, None], invf_ptr, ROPE, 1.0, EPS)
            q0 = q0.to(tl.float8e4nv)
            q1 = q1.to(tl.float8e4nv)
            qk_scale = qk_scale * QK_FACTOR
        else:
            q0 = _norm_rows(qp0, d[None, :], d[None, :] < 64, pr[:, None], invf_ptr, ROPE, QK_FACTOR,
                            EPS).to(tl.float16)
            q1 = _norm_rows(qp0 + 512, d[None, :], d[None, :] < 64, pr[:, None], invf_ptr, ROPE, QK_FACTOR,
                            EPS).to(tl.float16)
        m0 = tl.full([RH], float("-inf"), tl.float32)
        l0 = tl.zeros([RH], tl.float32)
        a0 = tl.zeros([RH, 64], tl.float32)
        m1 = tl.full([RH], float("-inf"), tl.float32)
        l1 = tl.zeros([RH], tl.float32)
        a1 = tl.zeros([RH, 64], tl.float32)
        for t0 in tl.range(lo, hi, BLOCK_N, num_stages=STAGES):
            t = t0 + tl.arange(0, BLOCK_N)
            tm = t < hi
            if PAGE == 1:
                row = tl.load(pt_row + t, mask=tm, other=0).to(tl.int64)
            else:
                row = tl.load(pt_row + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + t % PAGE
            offs = row[:, None] * KVROW + hp * 128 + d[None, :]
            k0 = tl.load(kc_ptr + offs, mask=tm[:, None], other=0.0, cache_modifier=".cg")
            k1 = tl.load(kc_ptr + offs + 64, mask=tm[:, None], other=0.0, cache_modifier=".cg")
            v0 = tl.load(vc_ptr + offs, mask=tm[:, None], other=0.0, cache_modifier=".cg")
            v1 = tl.load(vc_ptr + offs + 64, mask=tm[:, None], other=0.0, cache_modifier=".cg")
            valid = tm[None, :] & (t[None, :] <= pr[:, None])
            if WINDOW > 0:
                valid = valid & (t[None, :] > pr[:, None] - WINDOW)
            m0, l0, a0 = _online(q0, k0, v0, valid, m0, l0, a0, qk_scale)
            m1, l1, a1 = _online(q1, k1, v1, valid, m1, l1, a1, qk_scale)
        if NS == 1:
            _finish(a0 / l0[:, None], tok, hp * 16 + gi, d, vs, qkv_ptr, out_ptr, QKV_STRIDE, HQ, HKV, EPS)
            _finish(a1 / l1[:, None], tok, hp * 16 + 8 + gi, d, vs, qkv_ptr, out_ptr, QKV_STRIDE, HQ, HKV, EPS)
        else:
            _publish(m0, l0, a0, x, d, slot, ws_o, ws_l, RT)
            _publish(m1, l1, a1, RH + x, d, slot, ws_o, ws_l, RT)
    if NS > 1:
        tl.debug_barrier()
        done = tl.atomic_add(cnt_ptr + grp, 1, sem="acq_rel", scope="gpu")
        if done == NS - 1:
            _merge_finish(grp, b, hp, ws_o, ws_l, vs, qkv_ptr, out_ptr, QKV_STRIDE, HQ, HKV, L, NS, NSP, NSC, EPS)
            tl.atomic_xchg(cnt_ptr + grp, 0, sem="relaxed", scope="gpu")


def _plan(batch, pairs, q_len, window, max_keys):
    """(splits per (request, pair), block keys, stages, warps), from shapes only."""
    block, stages, target, warps, max_ns = TUNE[(q_len, "sliding" if window else "full")]
    keys = min(window + q_len - 1, max_keys) if window else max_keys
    ns = min(triton.cdiv(target, batch * pairs), triton.cdiv(keys, 2 * block), max_ns)
    return max(1, ns), block, stages, warps


def kernel_fn(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    assert d == 64 and hq == 8 * hkv and hkv % 2 == 0 and length in (1, 8)
    qkv = data["qkv"].reshape(batch * length, -1)
    dev = qkv.device
    st = _state(dev)
    pairs = hkv // 2
    window, theta = cfg["window"], cfg["rope_theta"]
    invf = _inv_freq(st, theta, dev) if theta else st["cnt"]
    pt = data["page_table"]
    ns, block, stages, warps = _plan(batch, pairs, length, window, pt.shape[1] * page)
    rows = 16 * length
    assert batch * pairs * ns * rows * 64 <= WS_FLOATS and batch * pairs <= MAX_GROUPS
    nsc = max(1, min(triton.next_power_of_2(ns), 16384 // (rows * 64)))
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=dev)
    _attn[(ns, pairs, batch)](
        qkv, data["cache_loc"], invf, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["k_scale"],
        data["v_scale"], st["o"], st["l"], st["cnt"], out, pt.stride(0),
        QKV_STRIDE=qkv.stride(0), HQ=hq, HKV=hkv, L=length, PAGE=page, WINDOW=window, ROPE=bool(theta), NS=ns,
        NSP=triton.next_power_of_2(ns), NSC=nsc, BLOCK_N=block, STAGES=stages, SCALE=cfg["sm_scale"] * LOG2E, QK_FACTOR=cfg["qk_scale_factor"],
        FP8_QK=VERIFY_FP8_QK, EPS=RMS_EPS, num_warps=warps)
    return out
