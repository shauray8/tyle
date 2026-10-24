"""Diagnostic timing (not a candidate): time a candidate's scored cases under several module-variable settings,
exactly as tune_attn does (CUDA graph replay, cold L2, replay cost subtracted, SGLang baseline on the same inputs),
but still time settings whose output is wrong (e.g. R2_DEBUG=1, gather only) and just flag them.

  python kernels/muse_attention_decode/candidates/r2_time.py CAND --cases 'layer full' \
      --set 'CUDA_DEC=(1,0,8,256,1,0)' --set 'CUDA_DEC=(1,0,8,256,4,0);R2_DEBUG=1'
"""
import argparse
import ast
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "harness"))
from judge import Graph, Problem, Side, case_label, l2_flusher, load_module, replay_overhead_us  # noqa: E402
from tune_attn import time_graph  # noqa: E402


def parse(setting):
    out = {}
    for part in filter(None, (s.strip() for s in setting.split(";"))):
        name, val = part.split("=", 1)
        out[name.strip()] = ast.literal_eval(val.strip())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--cases", default="")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--reps", type=int, default=15)
    args = ap.parse_args()
    prob = Problem("muse_attention_decode")
    mod = load_module(Path(args.candidate).resolve(), "r2_time_cand")
    base = Side("base", load_module(prob.dir / "baseline.py", "r2_time_base"), None)
    cand = Side("cand", mod, None)
    settings = [parse(s) for s in (args.set or [""])]
    defaults = {k: getattr(mod, k) for s in settings for k in s}
    flush = l2_flusher()
    overhead = replay_overhead_us(flush)
    cases = [c for c in prob.cases["scored"] if not args.cases or re.search(args.cases, f"{c['load']} {case_label(c)}")]
    print(f"{torch.cuda.get_device_name(0)}; overhead {overhead:.2f} us", flush=True)
    for case in cases:
        data = prob.input(case, case["seed"], None)
        base_us = time_graph(Graph(base, data), data, flush, overhead, args.reps)
        print(f"{case_label(case)[:80]}  SGLang {base_us:.1f} us", flush=True)
        for s, text in zip(settings, args.set or [""]):
            for k, v in defaults.items():
                setattr(mod, k, v)
            for k, v in s.items():
                setattr(mod, k, v)
            try:
                g = Graph(cand, data)
                g.load(data)
                g.graph.replay()
                torch.cuda.synchronize()
                ok, msg = prob.check(data, prob.raw(g.static, g.out).clone(), None)
                us = time_graph(g, data, flush, overhead, args.reps)
                print(f"    {us:8.1f} us  x{base_us / us:.3f}  {'ok  ' if ok else 'BAD '} {text}", flush=True)
                del g
            except Exception as e:
                print(f"    ERROR {type(e).__name__}: {str(e)[:300]}  {text}", flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
