# okc: problem=muse_attention_decode
"""v1: two Triton launches per call.

(a) _prologue, one program per (token, KV-head pair): q/k RMSNorm, q x 5.473, interleaved RoPE on sliding
    layers, k/v cast to E4M3 and stored at cache_loc; the normalized q goes to an fp16 scratch buffer.
(b) _attn, one program per (split, KV-head pair, request): both KV heads of a pair at once, so every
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
def _prologue(qkv_ptr, pos_ptr, loc_ptr, invf_ptr, ks_ptr, vs_ptr, kc_ptr, vc_ptr, qws_ptr,
              QKV_STRIDE: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, ROPE: tl.constexpr,
              QK_FACTOR: tl.constexpr, EPS: tl.constexpr):
    t = tl.program_id(0)
    hp = tl.program_id(1)
    pos = tl.load(pos_ptr + t)
    d = tl.arange(0, 64)
    g = tl.arange(0, 16)
    h = tl.arange(0, 2)
    base = qkv_ptr + t * QKV_STRIDE
    if ROPE:
        ang = pos.to(tl.float32) * tl.load(invf_ptr + d // 2)
        cs = libdevice.cos(ang)
        sn = libdevice.sin(ang)
        sn = tl.where(d % 2 == 0, -sn, sn)
    # queries of the pair: [16, 64]
    qo = (hp * 16 + g[:, None]) * 64
    q = tl.load(base + qo + d[None, :]).to(tl.float32)
    inv = tl.rsqrt(tl.sum(q * q, 1) / 64 + EPS)
    if ROPE:
        qp = tl.load(base + qo + (d ^ 1)[None, :]).to(tl.float32)
        q = q * cs[None, :] + qp * sn[None, :]
    q = q * (inv * QK_FACTOR)[:, None]
    tl.store(qws_ptr + (t * HQ + hp * 16 + g[:, None]) * 64 + d[None, :], q.to(tl.float16))
    # the pair's new key and value: [2, 64]
    ko = HQ * 64 + (hp * 2 + h[:, None]) * 64
    k = tl.load(base + ko + d[None, :]).to(tl.float32)
    kinv = tl.rsqrt(tl.sum(k * k, 1) / 64 + EPS)
    if ROPE:
        kp = tl.load(base + ko + (d ^ 1)[None, :]).to(tl.float32)
        k = k * cs[None, :] + kp * sn[None, :]
    k = k * kinv[:, None]
    v = tl.load(base + ko + HKV * 64 + d[None, :]).to(tl.float32)
    loc = tl.load(loc_ptr + t)
    dst = loc * (HKV * 64) + (hp * 2 + h[:, None]) * 64 + d[None, :]
    tl.store(kc_ptr + dst, (k / tl.load(ks_ptr)).to(kc_ptr.dtype.element_ty))
    tl.store(vc_ptr + dst, (v / tl.load(vs_ptr)).to(vc_ptr.dtype.element_ty))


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
def _attn(qws_ptr, qkv_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, ks_ptr, vs_ptr, ws_o, ws_l, cnt_ptr, out_ptr,
          PT_STRIDE, QKV_STRIDE: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr,
          PAGE: tl.constexpr, WINDOW: tl.constexpr, NS: tl.constexpr, BLOCK_N: tl.constexpr,
          STAGES: tl.constexpr, SCALE: tl.constexpr, EPS: tl.constexpr):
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
    q = tl.load(qws_ptr + (tok[:, None] * HQ + hp * 16 + g[:, None]) * 64 + d[None, :], mask=diag, other=0.0)
    pr = seq + j
    end = seq + L
    if WINDOW > 0:
        start = tl.maximum(seq - WINDOW + 1, 0)
    else:
        start = seq * 0
    chunk = tl.cdiv(tl.cdiv(end - start, NS), BLOCK_N) * BLOCK_N
    lo = start + sid * chunk
    hi = tl.minimum(end, lo + chunk)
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
    tokens = batch * length
    qws = torch.empty((tokens, hq, 64), dtype=torch.float16, device=dev)
    _prologue[(tokens, pairs)](
        qkv, data["positions"], data["cache_loc"], invf, data["k_scale"], data["v_scale"],
        data["k_cache"], data["v_cache"], qws,
        QKV_STRIDE=qkv.stride(0), HQ=hq, HKV=hkv, ROPE=bool(theta), QK_FACTOR=cfg["qk_scale_factor"],
        EPS=RMS_EPS, num_warps=2)
    pt = data["page_table"]
    ns = _splits(batch, pairs, length, window, pt.shape[1] * page)
    rows = length * 16
    assert batch * pairs * ns * rows * 64 <= WS_FLOATS and batch * pairs <= MAX_GROUPS
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=dev)
    _attn[(ns, pairs, batch)](
        qws, qkv, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["k_scale"], data["v_scale"],
        st["o"], st["l"], st["cnt"], out, pt.stride(0),
        QKV_STRIDE=qkv.stride(0), HQ=hq, HKV=hkv, L=length, PAGE=page, WINDOW=window, NS=ns, BLOCK_N=64,
        STAGES=3, SCALE=cfg["sm_scale"] * LOG2E, EPS=RMS_EPS, num_warps=4 if length == 1 else 8)
    return out
