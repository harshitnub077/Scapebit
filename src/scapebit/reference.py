"""The core idea: compare a kernel with exact math on the SAME low-bit codes.

Comparing with the full-precision model mixes two things: normal quantization loss and bugs.
Comparing with exact math on the codes leaves only rounding error, and that has a provable limit.
"""
from dataclasses import dataclass

import torch

UNIT = {torch.float32: 2.0**-24, torch.float16: 2.0**-11, torch.bfloat16: 2.0**-8}
TINY = {torch.float32: 2.0**-149, torch.float16: 2.0**-24, torch.bfloat16: 2.0**-133}


@dataclass
class Verdict:
    ok: bool
    bad: int            # elements outside the limit, or non-finite
    total: int
    worst_ratio: float  # largest error / limit; above 1 cannot be explained by rounding

    def __str__(self):
        word = "ok" if self.ok else "SUSPECT"
        return f"{word}: {self.bad}/{self.total} outside the limit, worst {self.worst_ratio:.3g}x"


def exact_matmul(x, q, out_dtype=torch.float32, acc_dtype=torch.float32, roundings=None):
    """Return (reference, limit) in float64 for y = x @ W.T, where W is given by its codes.

    The limit holds for ANY summation order, with or without FMA, as long as every intermediate
    is at least `acc_dtype` precision and the result is rounded once to `out_dtype`.
    It does not cover overflow. A kernel that legitimately uses lower precision inside
    needs a different `acc_dtype`: read its source, do not just loosen the limit until it passes.

    `roundings` is the most roundings any one term can pass through. The default suits any kernel.
    A kernel that adds part of the sum exactly, for example in integers, does fewer. Passing the
    smaller number gives a tighter limit that catches smaller bugs; justify it from the source.
    """
    a, z = q.terms()
    xd = x.double()
    ref = xd @ (a + z).T
    size = xd.abs() @ (a.abs() + z.abs()).T
    # Each input column gives a scaled-code term and an offset term: 2K terms, 2K - 1 additions,
    # plus at most 3 roundings per term (scale, multiply, group factor).
    most = 2 * x.shape[-1] + 3
    n = most if roundings is None else roundings
    u = UNIT[acc_dtype]
    if n * u >= 1:
        raise ValueError("no valid rounding limit: too many terms for this accumulator precision")
    limit = (n * u / (1 - n * u)) * size
    limit += UNIT[out_dtype] * (ref.abs() + limit) + TINY[out_dtype]
    limit += 2 * most * 2.0**-53 * size       # our own float64 rounding
    return ref, limit


def check(y, ref, limit) -> Verdict:
    err = (y.double() - ref).abs()
    ratio = err / limit
    bad = ~(err <= limit)                     # written this way so NaN counts as bad
    worst = ratio.nan_to_num(nan=float("inf")).max().item()
    return Verdict(not bad.any().item(), int(bad.sum()), bad.numel(), worst)


def split_error(y, ref, full_precision):
    """Relative size of the two error sources, both against the full-precision output.

    These are error norms in one layer. They are NOT shares of a model's accuracy drop.
    """
    fp = full_precision.double()
    base = fp.norm()
    return {"quantization": ((ref - fp).norm() / base).item(),
            "implementation": ((y.double() - ref).norm() / base).item()}
