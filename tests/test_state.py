"""A simulation of the pattern reported in vLLM issue #48898. It does not run vLLM.

The quantizer writes 231 scale columns, but the matmul pads its input and reads 232.
With zeroed memory the extra column is harmless. With old data in it, the output breaks.
"""
import torch

from scapebit import depends_on_stale_memory

K, GROUP, ALIGN = 3696, 16, 32
WRITTEN = K // GROUP                                     # 231
READ = (K + ALIGN - 1) // ALIGN * ALIGN // GROUP         # 232


def make_buffers():
    return [torch.empty(4, READ)]


def run(buffers, clear_padding):
    scales = buffers[0]
    scales[:, :WRITTEN] = 0.5
    if clear_padding:
        scales[:, WRITTEN:] = 0
    x = torch.ones(4, READ)
    x[:, WRITTEN:] = 0                                   # padded inputs are zero
    return (x * scales).sum(1)                           # but 0 * NaN is NaN


def test_shape_from_the_issue_is_misaligned():
    assert (WRITTEN, READ) == (231, 232)


def test_stale_padding_is_found():
    assert "nan" in depends_on_stale_memory(lambda b: run(b, False), make_buffers)


def test_fixed_version_passes():
    assert depends_on_stale_memory(lambda b: run(b, True), make_buffers) == []
