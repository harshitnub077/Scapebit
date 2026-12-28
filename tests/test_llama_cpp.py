import pytest
import torch

from scapebit import check, depends_on_stale_memory, exact_matmul
from scapebit.targets import llama_cpp as lc

pytestmark = pytest.mark.skipif(not lc.available(), reason="native/ is not built, see README")

PATHS = [pytest.param(p, marks=pytest.mark.skipif(
    lc.available() and p not in lc.paths(), reason=f"{p} is not compiled in on this CPU"))
    for p in lc.PATHS]


def setup(out=16, k=1024, batch=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, k, generator=g), lc.quantize(torch.randn(out, k, generator=g) * 0.02)


# --- the hand-offs around the kernel ---

def test_blocks_survive_a_round_trip():
    _, q = setup()
    again = lc.decode(lc.encode(q))
    assert torch.equal(again.codes, q.codes) and torch.equal(again.scale, q.scale)
    assert q.codes.min() == -8 and q.codes.max() == 7        # the whole code range is exercised


def test_weight_quantizer_is_within_one_step():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(16, 1024, generator=g) * 0.02
    q = lc.quantize(w)
    step = q.scale.abs().repeat_interleave(32, 1)
    # Code +8 does not exist, so the far end may be a full step off instead of half a step.
    assert ((q.terms()[0] - w).abs() <= step * 1.01).all()


def test_input_quantizer_matches_a_separate_version():
    """The reference trusts these codes, so they need a check of their own."""
    x, _ = setup()
    g = x.reshape(5, -1, 32)
    d = g.abs().amax(-1, keepdim=True) / 127
    expected = (g * (1 / d)).round() * d.half().float()
    assert torch.equal(lc.quantize_input(x), expected.reshape(x.shape))


# --- clean runs ---

@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("out,k,batch", [(8, 32, 1), (16, 96, 3), (40, 256, 4), (24, 4096, 17)])
def test_kernel_is_clean(path, threads, out, k, batch):
    x, q = setup(out, k, batch)
    v = check(lc.int4_matmul(x, q, path, threads), *lc.reference(x, q))
    assert v.ok, v


@pytest.mark.parametrize("path", PATHS)
def test_old_memory_does_not_matter(path):
    x, q = setup()
    assert depends_on_stale_memory(lambda b: lc.int4_matmul(x, q, path, buffers=b),
                                   lambda: lc.make_buffers(x, q)) == []


def test_old_memory_really_reaches_the_kernel():
    """Without this, the test above could pass because the buffers are never used."""
    x, q = setup()
    y, _, work = buffers = lc.make_buffers(x, q)
    lc.int4_matmul(x, q, buffers=buffers)
    assert y.any() and work.any()            # the kernel wrote its output and workspace here


# --- positive controls: break one hand-off, the limit must notice ---

def wrong_scale(q):
    q.scale[5, 3] = (q.scale[5, 3] * 1.25).half().float()    # must stay a float16 value


def swapped_row_scales(q):
    """What a repacker that interleaves rows could get wrong."""
    q.scale[[4, 5], 3] = q.scale[[5, 4], 3]


def swapped_nibbles(q):
    q.codes[5, 96:128] = q.codes[5, 96:128].roll(16)


def one_code_off_by_one(q):
    q.codes[5, 100] += 1 if q.codes[5, 100] < 7 else -1


BUGS = [wrong_scale, swapped_row_scales, swapped_nibbles, one_code_off_by_one]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("bug", BUGS)
def test_injected_bugs_are_caught(path, bug):
    x, q = setup(k=4096)
    ref = lc.reference(x, q)
    bug(q)                                   # the kernel gets broken weights, the reference did not
    v = check(lc.int4_matmul(x, q, path), *ref)
    rows = 2 if bug is swapped_row_scales else 1
    assert not v.ok and v.bad <= rows * len(x)


def test_general_limit_would_miss_a_single_wrong_code():
    """Why `roundings` exists: on a wide layer the default limit hides a one-code bug."""
    x, q = setup(k=4096)
    seen, tight = lc.quantize_input(x), lc.reference(x, q)
    loose = exact_matmul(seen, q)
    one_code_off_by_one(q)
    y = lc.int4_matmul(x, q)
    assert check(y, *loose).ok and not check(y, *tight).ok


# --- the adapter refuses what the format cannot hold ---

def test_unsupported_inputs_are_refused():
    x, q = setup()
    q.scale = q.scale * (1 + 2**-20)
    with pytest.raises(ValueError, match="float16"):
        lc.int4_matmul(x, q)
    with pytest.raises(ValueError, match="multiple"):
        lc.quantize(torch.zeros(4, 33))
    x, q = setup(out=7)
    with pytest.raises(RuntimeError, match="no repacked kernel"):
        lc.int4_matmul(x, q, "repack")
