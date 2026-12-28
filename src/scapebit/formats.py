"""Low-bit weight formats. Codes and scales are the ground truth, not the original weights."""
from dataclasses import dataclass

import torch


@dataclass
class GroupInt4:
    """Weight = codes * scale + zero, with one (scale, zero) pair per group of input columns.

    codes: int8 tensor [out, in], values in [-8, 7]
    scale, zero: float32 tensors [out, in / group]
    """
    codes: torch.Tensor
    scale: torch.Tensor
    zero: torch.Tensor
    group: int

    def terms(self):
        """Exact float64 scaled codes and offsets, each expanded to [out, in]."""
        s = self.scale.double().repeat_interleave(self.group, 1)
        z = self.zero.double().repeat_interleave(self.group, 1)
        return self.codes.double() * s, z


def quantize_int4(w: torch.Tensor, group: int = 32, symmetric: bool = False) -> GroupInt4:
    """Plain min/max or symmetric INT4. Enough to make test inputs; not a tuned quantizer."""
    n, k = w.shape
    if k % group:
        raise ValueError(f"input size {k} is not a multiple of group {group}")
    g = w.float().reshape(n, k // group, group)
    if symmetric:
        scale = (g.abs().amax(-1) / 7).clamp_min(1e-12)
        zero = torch.zeros_like(scale)
    else:
        lo, hi = g.amin(-1), g.amax(-1)
        scale = ((hi - lo) / 15).clamp_min(1e-12)
        zero = lo + 8 * scale
    codes = ((g - zero[..., None]) / scale[..., None]).round().clamp(-8, 7)
    return GroupInt4(codes.reshape(n, k).to(torch.int8), scale, zero, group)
