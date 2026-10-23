# okc: problem=muse_attention_decode
"""v2: one Triton launch per call (prologue + split-KV attention + merge + norm x gate).

_attn, one program per (split, KV-head pair, request). Every program recomputes its pair's queries from
qkv (RMSNorm, x 5.473, RoPE on sliding layers: [L, 16, 128] with cos/sin on [L, 1, 128] only). Old keys
[window start, seq_len) are split evenly over the NS programs; the last one also owns the L new keys: it
normalizes/RoPEs them, stores E4M3 k/v at cache_loc, barriers, and reads them back like any other row
(no other program reads rows >= seq_len, so there is no inter-program hazard). Both KV heads of a pair
are handled at once, so every
    cache row read is one whole 128 B line. The pair's 16 query heads x L tokens are the MMA M rows;
    Q is block-diagonal [R, 128] (row of KV head h is zero outside columns h*64..h*64+63), so
    S = Q @ K_rowᵀ is exact per head and P @ V_row keeps the diagonal blocks. Online softmax in the
    exp2 domain, fp16 operands (K/V upconverted from E4M3), fp32 accumulation. Splits write
    normalized partials + log-sum-exp; a self-resetting counter elects the last program per
    (request, pair), which merges in split order and applies RMSNorm x sigmoid(gate).
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

LOG2E = 1.4426950408889634
RMS_EPS = 1e-5
WS_FLOATS = 16 << 20       # fp32 partial outputs (64 MiB)
MAX_GROUPS = 1 << 16       # counters, one per (request, KV-head pair)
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
def _rope_cs(seq, j, d, invf_ptr):
    """cos and signed sin of interleaved RoPE at positions seq + j for dims d (pairs 2i, 2i+1)."""
    ang = (seq + j).to(tl.float32) * tl.load(invf_ptr + d // 2)
    sn = libdevice.sin(ang)
    return libdevice.cos(ang), tl.where(d % 2 == 0, -sn, sn)


@triton.jit
def _load_q(qkv_ptr, b, hp, seq, invf_ptr, QKV_STRIDE: tl.constexpr, L: tl.constexpr, ROPE: tl.constexpr,
            QK_FACTOR: tl.constexpr, EPS: tl.constexpr):
    """The pair's queries as the block-diagonal fp16 MMA operand [L*16, 128]."""
    j = tl.arange(0, L)[:, None, None]
    g = tl.arange(0, 16)[None, :, None]
    c = tl.arange(0, 128)[None, None, :]
    d = c % 64
    diag = (g // 8) == (c // 64)
    ptr = qkv_ptr + (b * L + j) * QKV_STRIDE + (hp * 16 + g) * 64
    q = tl.load(ptr + d, mask=diag, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(q * q, 2) / 64 + EPS)
    if ROPE:
        cs, sn = _rope_cs(seq, j, d, invf_ptr)  # [L, 1, 128]
        qp = tl.load(ptr + (d ^ 1), mask=diag, other=0.0).to(tl.float32)
        q = q * cs + qp * sn
    q = q * (inv * QK_FACTOR)[:, :, None]
    return tl.reshape(q, (L * 16, 128)).to(tl.float16)


@triton.jit
def _new_kv(qkv_ptr, b, hp, seq, loc_ptr, invf_ptr, ks_ptr, vs_ptr, kc_ptr, vc_ptr, QKV_STRIDE: tl.constexpr,
            HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, ROPE: tl.constexpr, EPS: tl.constexpr):
    """Normalize (+RoPE) the block's new keys of the pair, store E4M3 k/v at cache_loc, then barrier."""
    j = tl.arange(0, L)[:, None, None]
    h = tl.arange(0, 2)[None, :, None]
    d = tl.arange(0, 64)[None, None, :]
    tok = b * L + j
    ptr = qkv_ptr + tok * QKV_STRIDE + HQ * 64 + (hp * 2 + h) * 64
    k = tl.load(ptr + d).to(tl.float32)
    inv = tl.rsqrt(tl.sum(k * k, 2) / 64 + EPS)
    if ROPE:
        cs, sn = _rope_cs(seq, j, d, invf_ptr)  # [L, 1, 64]
        kp = tl.load(ptr + (d ^ 1)).to(tl.float32)
        k = k * cs + kp * sn
    k = k * inv[:, :, None]
    v = tl.load(ptr + HKV * 64 + d).to(tl.float32)
    dst = tl.load(loc_ptr + tok) * (HKV * 64) + (hp * 2 + h) * 64 + d
    tl.store(kc_ptr + dst, (k / tl.load(ks_ptr)).to(kc_ptr.dtype.element_ty))
    tl.store(vc_ptr + dst, (v / tl.load(vs_ptr)).to(vc_ptr.dtype.element_ty))
    tl.debug_barrier()


@triton.jit
def _finish(o, diag, tok, g, d, hp, qkv_ptr, out_ptr, QKV_STRIDE: tl.constexpr, HQ: tl.constexpr,
            HKV: tl.constexpr, EPS: tl.constexpr):
    o = tl.where(diag, o, 0.0)
    o = o * tl.rsqrt(tl.sum(o * o, 1) / 64 + EPS)[:, None]
    gate = tl.load(qkv_ptr + tok[:, None] * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (hp * 16 + g[:, None]) * 64 + d[None, :],
                   mask=diag, other=0.0).to(tl.float32)
    o = o / (1.0 + tl.math.exp2(-gate * 1.4426950408889634))
    tl.store(out_ptr + tok[:, None] * (HQ * 64) + (hp * 16 + g[:, None]) * 64 + d[None, :], o.to(tl.bfloat16),
             mask=diag)


@triton.jit
def _attn(qkv_ptr, loc_ptr, invf_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, ks_ptr, vs_ptr, ws_o, ws_l, cnt_ptr,
          out_ptr, PT_STRIDE, QKV_STRIDE: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr,
          PAGE: tl.constexpr, WINDOW: tl.constexpr, ROPE: tl.constexpr, NS: tl.constexpr, BLOCK_N: tl.constexpr,
          STAGES: tl.constexpr, SCALE: tl.constexpr, QK_FACTOR: tl.constexpr, EPS: tl.constexpr):
    sid = tl.program_id(0)
    hp = tl.program_id(1)
    b = tl.program_id(2)
    R: tl.constexpr = L * 16
    seq = tl.load(seq_ptr + b)
    r = tl.arange(0, R)
    c = tl.arange(0, 128)
    j = r // 16
    g = r % 16
    d = c % 64
    diag = (g[:, None] // 8) == (c[None, :] // 64)
    tok = b * L + j
    pr = seq + j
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
        _new_kv(qkv_ptr, b, hp, seq, loc_ptr, invf_ptr, ks_ptr, vs_ptr, kc_ptr, vc_ptr, QKV_STRIDE, HQ, HKV, L,
                ROPE, EPS)
        hi = end
    q = _load_q(qkv_ptr, b, hp, seq, invf_ptr, QKV_STRIDE, L, ROPE, QK_FACTOR, EPS)
    qk_scale = SCALE * tl.load(ks_ptr)
    m_i = tl.full([R], float("-inf"), tl.float32)
    l_i = tl.zeros([R], tl.float32)
    acc = tl.zeros([R, 128], tl.float32)
    pt_row = pt_ptr + b * PT_STRIDE
    for t0 in tl.range(lo, hi, BLOCK_N, num_stages=STAGES):
        t = t0 + tl.arange(0, BLOCK_N)
        tm = t < hi
        if PAGE == 1:
            row = tl.load(pt_row + t, mask=tm, other=0).to(tl.int64)
        else:
            row = tl.load(pt_row + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + t % PAGE
        offs = row[:, None] * (HKV * 64) + hp * 128 + c[None, :]
        k = tl.load(kc_ptr + offs, mask=tm[:, None], other=0.0, cache_modifier=".cg")
        v = tl.load(vc_ptr + offs, mask=tm[:, None], other=0.0, cache_modifier=".cg")
        s = tl.dot(q, tl.trans(k.to(tl.float16))) * qk_scale
        valid = (t[None, :] <= pr[:, None]) & tm[None, :]
        if WINDOW > 0:
            valid = valid & (t[None, :] > pr[:, None] - WINDOW)
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_use)
        p = tl.math.exp2(s - m_use[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = tl.dot(p.to(tl.float16), v.to(tl.float16), acc * alpha[:, None])
        m_i = m_new
    vs = tl.load(vs_ptr)
    if NS == 1:
        _finish(acc * (vs / l_i)[:, None], diag, tok, g, d, hp, qkv_ptr, out_ptr, QKV_STRIDE, HQ, HKV, EPS)
    else:
        grp = b * (HKV // 2) + hp
        slot = grp * NS + sid
        seen = l_i > 0
        lse = tl.where(seen, m_i + tl.log2(tl.where(seen, l_i, 1.0)), float("-inf"))
        o = acc / tl.where(seen, l_i, 1.0)[:, None]
        tl.store(ws_o + slot * (R * 64) + r[:, None] * 64 + d[None, :], o, mask=diag, cache_modifier=".cg")
        tl.store(ws_l + slot * R + r, lse, cache_modifier=".cg")
        tl.debug_barrier()
        done = tl.atomic_add(cnt_ptr + grp, 1, sem="acq_rel", scope="gpu")
        if done == NS - 1:
            mx = tl.full([R], float("-inf"), tl.float32)
            den = tl.zeros([R], tl.float32)
            acc2 = tl.zeros([R, 128], tl.float32)
            for s2 in range(NS):
                sl = grp * NS + s2
                ls = tl.load(ws_l + sl * R + r, cache_modifier=".cg")
                os_ = tl.load(ws_o + sl * (R * 64) + r[:, None] * 64 + d[None, :], mask=diag, other=0.0,
                              cache_modifier=".cg")
                m_new = tl.maximum(mx, ls)
                m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
                a = tl.math.exp2(mx - m_use)
                w = tl.math.exp2(ls - m_use)
                den = den * a + w
                acc2 = acc2 * a[:, None] + os_ * w[:, None]
                mx = m_new
            _finish(acc2 * (vs / den)[:, None], diag, tok, g, d, hp, qkv_ptr, out_ptr, QKV_STRIDE, HQ, HKV, EPS)
            tl.atomic_xchg(cnt_ptr + grp, 0, sem="relaxed", scope="gpu")


def _splits(batch, pairs, q_len, window, max_keys):
    """Splits per (request, pair), from shapes only."""
    rows = batch * pairs
    if window:
        keys = min(window + q_len - 1, max_keys)
        ns = min(triton.cdiv(160, rows), triton.cdiv(keys, 128))
    else:
        keys = max_keys
        ns = min(triton.cdiv(264, rows), triton.cdiv(keys, 256), 64 if q_len == 1 else 32)
    return max(1, ns)


def kernel_fn(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    assert d == 64 and hq == 8 * hkv and hkv % 2 == 0
    qkv = data["qkv"].reshape(batch * length, -1)
    dev = qkv.device
    st = _state(dev)
    pairs = hkv // 2
    window, theta = cfg["window"], cfg["rope_theta"]
    invf = _inv_freq(st, theta, dev) if theta else st["cnt"]
    pt = data["page_table"]
    ns = _splits(batch, pairs, length, window, pt.shape[1] * page)
    rows = length * 16
    assert batch * pairs * ns * rows * 64 <= WS_FLOATS and batch * pairs <= MAX_GROUPS
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=dev)
    _attn[(ns, pairs, batch)](
        qkv, data["cache_loc"], invf, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["k_scale"],
        data["v_scale"], st["o"], st["l"], st["cnt"], out, pt.stride(0),
        QKV_STRIDE=qkv.stride(0), HQ=hq, HKV=hkv, L=length, PAGE=page, WINDOW=window, ROPE=bool(theta), NS=ns,
        BLOCK_N=64, STAGES=3, SCALE=cfg["sm_scale"] * LOG2E, QK_FACTOR=cfg["qk_scale_factor"], EPS=RMS_EPS, num_warps=4 if length == 1 else 8)
    return out
