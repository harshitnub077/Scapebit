"""PyTorch's INT4 CPU kernel truncates bfloat16 results on ARM instead of rounding them.

Needs only PyTorch:  python repro/pytorch_int4_bf16_truncation.py
Exit code: 1 if the kernel truncates, 0 if it rounds to nearest, 2 if it does neither.

The kernel adds up in float32 for every input type and converts once, when it stores the result.
So we run it twice on the same numbers, once with float32 storage and once with 16-bit storage.
The two runs differ only in that last conversion, which lets us see it on its own.

Source, v2.16.0, aten/src/ATen/native/cpu/int4mm_kernel.cpp, the __aarch64__ section:
store_float32x4(BFloat16*, float32x4_t) shifts the float32 bits right by 16 and keeps the low half.
That drops 16 bits without rounding. The float16 version uses vcvt_f16_f32, which rounds.
"""
import platform
import sys

import torch

GROUP = 32
SHAPES = [(16, 32, 1), (32, 1024, 4), (112, 4096, 17)]       # out, in, batch
SEEDS = range(5)


def kernel(x, codes, scale, zero, dtype):
    packed = torch._convert_weight_to_int4pack_for_cpu(codes, 1)
    params = torch.stack([scale, zero], -1).transpose(0, 1).contiguous().to(dtype)
    return torch._weight_int4pack_mm_for_cpu(x.to(dtype), packed, GROUP, params)


def truncate_to_bf16(y):
    return (y.view(torch.int32) & ~0xFFFF).view(torch.float32).bfloat16()


def outputs(dtype):
    """The same matmuls stored as float32 and as `dtype`. Inputs are exact in both."""
    full, short = [], []
    for out, k, batch in SHAPES:
        for seed in SEEDS:
            g = torch.Generator().manual_seed(seed)
            x = torch.randn(batch, k, generator=g).to(dtype).float()
            codes = torch.randint(0, 16, (out, k), generator=g, dtype=torch.int32)
            scale = (torch.rand(out, k // GROUP, generator=g) * 0.01).to(dtype).float()
            zero = (torch.randn(out, k // GROUP, generator=g) * 0.01).to(dtype).float()
            full.append(kernel(x, codes, scale, zero, torch.float32).flatten())
            short.append(kernel(x, codes, scale, zero, dtype).flatten())
    return torch.cat(full), torch.cat(short)


def share(a, b):
    return (a == b).float().mean().item()


def main():
    print(f"PyTorch {torch.__version__}, commit {torch.version.git_version}")
    print(f"{platform.platform()}, {platform.machine()}, "
          f"CPU capability {torch.backends.cpu.get_cpu_capability()}")
    print(f"shapes (out, in, batch) {SHAPES}, seeds {list(SEEDS)}\n")

    full, half = outputs(torch.float16)
    print(f"float16 control: {share(half, full.half()):.1%} of {len(full)} outputs are rounded to nearest")

    full, y = outputs(torch.bfloat16)
    nearest, cut = share(y, full.bfloat16()), share(y, truncate_to_bf16(full))
    bias = ((y.double().abs() - full.double().abs()) / full.double().abs()).mean().item()
    print(f"bfloat16:        {nearest:.1%} of {len(full)} outputs are rounded to nearest")
    print(f"                 {cut:.1%} are truncated")
    print(f"                 average change in magnitude {bias:+.3%} (rounding should give about 0)\n")

    if cut == 1 and nearest < 1:
        print("RESULT: this kernel truncates to bfloat16")
        return 1
    if nearest == 1:
        print("RESULT: this kernel rounds to nearest, so the problem is not present here")
        return 0
    print("RESULT: neither pattern explains every output, so look closer before drawing conclusions")
    return 2


if __name__ == "__main__":
    sys.exit(main())
