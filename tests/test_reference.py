import pytest
import torch

from scapebit import check, exact_matmul, quantize_int4

K, GROUP = 1024, 32


def simulated_kernel(x, q):
    """A correct float32 kernel, written separately from the reference."""
    acc = torch.zeros(x.shape[0], q.codes.shape[0])
    for b in reversed(range(x.shape[1] // q.group)):
        s = slice(b * q.group, (b + 1) * q.group)
        acc += (x[:, s] @ q.codes[:, s].float().T) * q.scale[:, b]
        acc += x[:, s].sum(1, keepdim=True) * q.zero[:, b]
    return acc


def setup(seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(64, K, generator=g) * 0.02
    return torch.randn(8, K, generator=g), quantize_int4(w, GROUP)


def stale_last_scale(q):
    q.scale[:, -1] = q.scale[:, -2]


def swapped_scales_in_one_row(q):
    q.scale[5, [3, 4]] = q.scale[5, [4, 3]]


def dropped_last_column(q):
    q.codes[:, -1] = 0


def swapped_nibbles(q):
    q.codes[:, [224, 225]] = q.codes[:, [225, 224]]


def slightly_wrong_scale(q):
    q.scale *= 1 + 2**-7


@pytest.mark.parametrize("seed", range(20))
def test_correct_kernel_is_never_flagged(seed):
    x, q = setup(seed)
    v = check(simulated_kernel(x, q), *exact_matmul(x, q))
    assert v.ok, v


@pytest.mark.parametrize("bug", [stale_last_scale, swapped_scales_in_one_row, dropped_last_column,
                                 swapped_nibbles, slightly_wrong_scale])
def test_injected_bugs_are_flagged(bug):
    x, q = setup()
    ref = exact_matmul(x, q)
    bug(q)                                   # break the kernel's copy after taking the reference
    assert not check(simulated_kernel(x, q), *ref).ok


def test_nan_is_flagged():
    x, q = setup()
    y = simulated_kernel(x, q)
    y[0, 0] = float("nan")
    assert check(y, *exact_matmul(x, q)).bad == 1
