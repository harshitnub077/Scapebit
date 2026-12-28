import platform

import pytest
import torch

from scapebit import check, exact_matmul, quantize_int4
from scapebit.cli import DTYPES, run_case
from scapebit.targets.torch_cpu import int4_matmul

# On ARM this kernel truncates bfloat16 results instead of rounding them, so it breaks the limit.
# See repro/pytorch_int4_bf16_truncation.py. The limit is right; do not loosen it.
# strict: if PyTorch fixes this, these tests fail as XPASS, and the mark should be removed.
BF16 = pytest.param("bfloat16", marks=pytest.mark.xfail(
    platform.machine() in ("arm64", "aarch64"), raises=AssertionError, strict=True,
    reason="PyTorch truncates bfloat16 on ARM"))


@pytest.mark.parametrize("dtype", ["float32", BF16, "float16"])
@pytest.mark.parametrize("shape", [(32, 32, 32, 1), (32, 48, 96, 5), (128, 112, 1024, 17)])
def test_torch_int4_cpu_kernel(dtype, shape):
    r = run_case(dtype, *shape)
    assert r["ok"], r


@pytest.mark.parametrize("dtype", ["float32", BF16, "float16"])
def test_tampered_scale_is_caught_on_the_real_kernel(dtype):
    """Positive control: the limit must be tight enough to notice one wrong scale."""
    t = DTYPES[dtype]
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 1024, generator=g).to(t)
    q = quantize_int4(torch.randn(32, 1024, generator=g) * 0.02, 32)
    q.scale, q.zero = q.scale.to(t).float(), q.zero.to(t).float()
    ref = exact_matmul(x, q, out_dtype=t)
    assert check(int4_matmul(x, q), *ref).ok
    q.scale[5, 3] *= 1.25
    v = check(int4_matmul(x, q), *ref)
    assert not v.ok and v.bad <= 4           # only output row 5 can be wrong
