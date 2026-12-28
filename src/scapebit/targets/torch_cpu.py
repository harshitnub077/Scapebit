"""PyTorch's INT4 CPU kernel. It runs on any laptop, so it is the first real target."""
import torch

GROUPS = (32, 64, 128, 256)


def int4_matmul(x: torch.Tensor, q) -> torch.Tensor:
    if q.group not in GROUPS:
        raise ValueError(f"PyTorch supports groups {GROUPS}, got {q.group}")
    unsigned = q.codes.to(torch.int32) + 8
    packed = torch._convert_weight_to_int4pack_for_cpu(unsigned, 1)
    params = torch.stack([q.scale, q.zero], -1).transpose(0, 1).contiguous().to(x.dtype)
    return torch._weight_int4pack_mm_for_cpu(x, packed, q.group, params)
