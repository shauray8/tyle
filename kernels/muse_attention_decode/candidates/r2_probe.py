"""Round-2 probe (not a candidate): which drop-in kernels exist in the judge image, and how fast FlashInfer's paged
decode is on the scored full-layer decode shapes (page_size 1, FP8 KV), timed like tune_attn (CUDA graph replay,
cold L2, replay cost subtracted, SGLang baseline on the same inputs). FlashInfer's plan() is host-side and needs the
real lengths, so it cannot run inside a graph-captured kernel_fn; it is done outside the timed graph here, which makes
this an upper bound on what a drop-in could give.

  python kernels/muse_attention_decode/candidates/r2_probe.py
"""
import importlib
import inspect
import statistics
import sys
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "harness"))
from judge import Graph, Problem, Side, case_label, l2_flusher, load_module, replay_overhead_us  # noqa: E402


def facts():
    import flashinfer
    print("flashinfer", flashinfer.__version__)
    for name in ("xqa", "xqa_batch_decode_with_kv_cache", "BatchDecodeWithPagedKVCacheWrapper", "BatchAttention",
                 "trtllm_batch_decode_with_kv_cache", "BatchPrefillWithPagedKVCacheWrapper"):
        obj = getattr(flashinfer, name, None)
        if obj is None:
            print(f"  {name}: absent")
            continue
        try:
            sig = inspect.signature(obj.plan if hasattr(obj, "plan") else obj)
        except Exception as e:
            sig = f"? {e}"
        print(f"  {name}{' .plan' if hasattr(obj, 'plan') else ''}: {str(sig)[:400]}")
    try:
        xq = importlib.import_module("flashinfer.xqa")
        src = inspect.getsource(xq)
        for i, line in enumerate(src.splitlines()):
            if "page_size" in line and ("assert" in line or "raise" in line or " in (" in line or "not in" in line):
                print(f"  xqa.py:{i + 1}: {line.strip()[:160]}")
    except Exception as e:
        print("  flashinfer.xqa:", type(e).__name__, str(e)[:200])
    for mod in ("sglang.kernels.ops.muse_spark_v12", "sglang.kernels.ops.muse_spark_v12.helion_megakernels", "helion"):
        try:
            m = importlib.import_module(mod)
            print(f"  {mod}: ok {getattr(m, '__file__', '')}")
        except Exception as e:
            print(f"  {mod}: {type(e).__name__} {str(e)[:160]}")


def time_fn(fn, flush, overhead, reps=20):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(reps):
        flush()
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000 - overhead)
    return statistics.median(ts)


def flashinfer_decode(data, ws):
    import flashinfer
    cfg = data["config"]
    b, hq, hkv = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"]
    lens = data["cache_seqlens"].long()  # includes the new token (written by the prologue in a real kernel)
    pt = data["page_table"]
    idx = torch.cat([pt[i, : int(lens[i])] for i in range(b)]).int()
    indptr = torch.zeros(b + 1, dtype=torch.int32, device=pt.device)
    indptr[1:] = torch.cumsum(lens, 0).int()
    last = torch.ones(b, dtype=torch.int32, device=pt.device)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", use_tensor_cores=True)
    w.plan(indptr, idx, last, hq, hkv, 64, 1, q_data_type=torch.bfloat16, kv_data_type=torch.float8_e4m3fn,
           sm_scale=cfg["sm_scale"] * cfg["qk_scale_factor"])
    q = torch.randn(b, hq, 64, dtype=torch.bfloat16, device=pt.device)
    return lambda: w.run(q, (data["k_cache"], data["v_cache"]))


def main():
    facts()
    prob = Problem("muse_attention_decode")
    base = Side("base", load_module(prob.dir / "baseline.py", "probe_base"), None)
    flush = l2_flusher()
    overhead = replay_overhead_us(flush)
    ws = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    for case in prob.cases["scored"]:
        if case.get("layer") != "full" or case.get("q_len", 1) != 1:
            continue
        data = prob.input(case, case["seed"], None)
        g = Graph(base, data)
        reps = []
        for _ in range(20):
            g.load(data)
            flush()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            g.graph.replay()
            e1.record()
            e1.synchronize()
            reps.append(e0.elapsed_time(e1) * 1000 - overhead)
        base_us = statistics.median(reps)
        try:
            fi_us = time_fn(flashinfer_decode(data, ws), flush, overhead)
            print(f"{case_label(case)[:70]:70} SGLang {base_us:7.1f} us | FlashInfer decode (attention only) {fi_us:7.1f} us",
                  flush=True)
        except Exception as e:
            print(f"{case_label(case)[:70]:70} SGLang {base_us:7.1f} us | FlashInfer: {type(e).__name__} {str(e)[:300]}")
            traceback.print_exc(limit=3)


if __name__ == "__main__":
    main()
