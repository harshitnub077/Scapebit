"""Sweep a real kernel over shapes and dtypes:  scapebit --out results/torch_cpu.json"""
import argparse
import dataclasses
import json
import platform

import torch

from .formats import GroupInt4, quantize_int4
from .reference import check, exact_matmul, split_error
from .targets import torch_cpu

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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", help="write every case to this JSON file")
    a = ap.parse_args(argv)
    rows = [run_case(*c) for c in cases()]
    for d in DTYPES:
        r = [x for x in rows if x["dtype"] == d]
        bad = [x for x in r if not x["ok"]]
        print(f"{d:9} {len(r):4} cases  {len(bad):3} suspect  "
              f"worst error {max(x['worst_ratio'] for x in r):.3g}x the limit")
        for x in bad[:5]:
            print("   ", x)
    if a.out:
        info = {"target": "torch INT4 CPU kernel", "torch": torch.__version__,
                "cpu": torch.backends.cpu.get_cpu_capability(), "machine": platform.machine()}
        with open(a.out, "w") as f:
            json.dump({"environment": info, "cases": rows}, f, indent=1)
    return int(any(not x["ok"] for x in rows))


if __name__ == "__main__":
    raise SystemExit(main())
