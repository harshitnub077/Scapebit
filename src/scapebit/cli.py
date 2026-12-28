"""Sweep a real kernel over many shapes:

  scapebit --out results/torch_cpu.json
  scapebit --target llama_cpp --out results/llama_cpp_q4_0.json
"""
import argparse
import dataclasses
import json
import platform
import subprocess
import sys

import torch

from .formats import GroupInt4, quantize_int4
from .reference import check, exact_matmul, split_error
from .targets import llama_cpp, torch_cpu

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def cases():
    for dtype in DTYPES:
        for group in (32, 128):
            for out in (16, 32, 48, 64, 80, 112):       # the kernel requires multiples of 16
                for blocks in (1, 3, 8):
                    for batch in (1, 3, 4, 5, 17):      # around the row-unroll sizes
                        yield dtype, group, out, group * blocks, batch


def run_case(dtype, group, out, k, batch, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(out, k, generator=g) * 0.02
    x = torch.randn(batch, k, generator=g).to(DTYPES[dtype])
    q = quantize_int4(w, group)
    # The kernel stores scales in x's dtype, so the codes' true scales are the rounded ones.
    q = GroupInt4(q.codes, q.scale.to(x.dtype).float(), q.zero.to(x.dtype).float(), group)
    y = torch_cpu.int4_matmul(x, q)
    ref, limit = exact_matmul(x, q, out_dtype=x.dtype)
    return {"dtype": dtype, "group": group, "out": out, "in": k, "batch": batch,
            **dataclasses.asdict(check(y, ref, limit)),
            **split_error(y, ref, x.double() @ w.double().T)}


def llama_cases():
    for path in llama_cpp.paths():
        # Repacked kernels need a multiple of 4 or 8 rows. The others take any number.
        for out in (8, 24, 40, 104) + (() if path == "repack" else (1, 7, 13)):
            for k in (32, 96, 256, 4096):
                for batch in (1, 2, 3, 4, 5, 17):   # gemm handles rows in fours, gemv the rest
                    for threads in (1, 3, 8):       # threads split the rows into chunks
                        yield path, out, k, batch, threads


def run_llama_case(path, out, k, batch, threads, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(out, k, generator=g) * 0.02
    x = torch.randn(batch, k, generator=g)
    q = llama_cpp.quantize(w)
    y = llama_cpp.int4_matmul(x, q, path, threads)
    ref, limit = llama_cpp.reference(x, q)
    return {"path": path, "out": out, "in": k, "batch": batch, "threads": threads, "seed": seed,
            **dataclasses.asdict(check(y, ref, limit)),
            **split_error(y, ref, x.double() @ w.double().T)}


def cpu_name():
    if sys.platform == "darwin":
        cmd = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.strip()
    try:
        with open("/proc/cpuinfo") as f:
            return next(s.split(":")[1].strip() for s in f if s.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=["torch_cpu", "llama_cpp"], default="torch_cpu")
    ap.add_argument("--out", help="write every case to this JSON file")
    a = ap.parse_args(argv)
    if a.target == "torch_cpu":
        key, names, rows = "dtype", list(DTYPES), [run_case(*c) for c in cases()]
        info = {"target": "torch INT4 CPU kernel", "torch": torch.__version__,
                "commit": torch.version.git_version,
                "cpu": torch.backends.cpu.get_cpu_capability(), "machine": platform.machine()}
    else:
        key, names = "path", llama_cpp.paths()
        rows = [run_llama_case(*c) for c in llama_cases()]
        info = {"target": "llama.cpp Q4_0 CPU kernels", "library": llama_cpp.version(),
                "torch": torch.__version__, "cpu": cpu_name(), "machine": platform.machine()}
    for d in names:
        r = [x for x in rows if x[key] == d]
        bad = [x for x in r if not x["ok"]]
        print(f"{d:9} {len(r):4} cases  {len(bad):3} suspect  "
              f"worst error {max(x['worst_ratio'] for x in r):.3g}x the limit")
        for x in bad[:5]:
            print("   ", x)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"environment": info, "cases": rows}, f, indent=1)
    return int(any(not x["ok"] for x in rows))


if __name__ == "__main__":
    raise SystemExit(main())
