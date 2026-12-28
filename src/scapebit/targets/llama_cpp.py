"""llama.cpp's Q4_0 CPU kernels, run through the small C wrapper in native/.

Q4_0 stores weights in blocks of 32: one float16 scale and 32 four-bit codes, with no offset.
The kernel also turns its input into 8-bit codes (Q8_0) before multiplying. That is normal
quantization loss, not a bug, so the reference must use those input codes too.

One matmul has three hand-offs: quantizer -> packer -> kernel for the weights, and
quantizer -> kernel for the input. Three real code paths can do the work:

  repack     weights rearranged at load time, 4 or 8 rows interleaved (llama.cpp's default)
  llamafile  plain layout, tinyBLAS kernel (not compiled in on ARM chips with i8mm, such as M2+)
  vecdot     plain layout, one or two rows at a time
"""
import ctypes
import os
import sys
from pathlib import Path

import numpy as np
import torch

from ..formats import GroupInt4
from ..reference import exact_matmul

GROUP = 32
PATHS = {"repack": 0, "llamafile": 1, "vecdot": 2}
Q4_0 = np.dtype([("scale", "<f2"), ("codes", "u1", 16)])     # 18 bytes for 32 weights
Q8_0 = np.dtype([("scale", "<f2"), ("codes", "i1", 32)])     # 34 bytes for 32 inputs
ERRORS = {1: "out of memory", 2: "no repacked kernel for this shape on this CPU",
          3: "work buffer too small", 4: "ggml failed", 5: "llamafile kernels are not compiled in on this CPU"}

_lib = None


def library_path():
    name = "libscapebit_ggml" + (".dylib" if sys.platform == "darwin" else ".so")
    default = Path(__file__).resolve().parents[3] / "native" / "build" / name
    return Path(os.environ.get("SCAPEBIT_GGML", default))


def available():
    return library_path().exists()


def _load():
    global _lib
    if _lib is None:
        if not available():
            raise RuntimeError(f"{library_path()} is missing. Build it:\n"
                               "  cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release\n"
                               "  cmake --build native/build -j --target scapebit_ggml")
        lib = ctypes.CDLL(str(library_path()))
        ptr, i64, num = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
        lib.sb_version.restype = ctypes.c_char_p
        lib.sb_quantize_q4_0.argtypes = lib.sb_quantize_q8_0.argtypes = [ptr, ptr, i64, i64]
        lib.sb_quantize_q4_0.restype = lib.sb_quantize_q8_0.restype = None
        lib.sb_mul_mat.argtypes = [num, num, i64, i64, i64, ptr, ptr, ptr, ptr, ptr,
                                   ctypes.c_size_t]
        lib.sb_mul_mat.restype = num
        _lib = lib
    return _lib


def version():
    return _load().sb_version().decode()


def paths():
    """The code paths that exist in this build."""
    return [p for p in PATHS if p != "llamafile" or _load().sb_has_llamafile()]


def _f32(t):
    """A contiguous float32 array [rows, k] that is safe to hand to C."""
    if t.dim() != 2 or t.shape[1] % GROUP or 0 in t.shape:
        raise ValueError(f"need [rows, k] with k a multiple of {GROUP}, got {tuple(t.shape)}")
    return np.ascontiguousarray(t.detach().float().numpy())


def quantize(w) -> GroupInt4:
    """Quantize weights with llama.cpp's own Q4_0 quantizer."""
    w = _f32(w)
    blocks = np.zeros((w.shape[0], w.shape[1] // GROUP), Q4_0)
    _load().sb_quantize_q4_0(w.ctypes.data, blocks.ctypes.data, w.shape[1], w.shape[0])
    return decode(blocks)


def decode(blocks) -> GroupInt4:
    """What Q4_0 blocks mean, exactly: low nibbles hold columns 0-15, high nibbles 16-31."""
    b = blocks["codes"]
    codes = np.concatenate([b & 15, b >> 4], -1).astype(np.int8) - 8
    scale = torch.from_numpy(blocks["scale"].astype(np.float32))
    return GroupInt4(torch.from_numpy(codes.reshape(len(blocks), -1)), scale,
                     torch.zeros_like(scale), GROUP)


def encode(q: GroupInt4):
    """The inverse of decode. Refuses anything Q4_0 cannot store exactly."""
    if q.group != GROUP or q.zero.any():
        raise ValueError("Q4_0 needs groups of 32 and no offset")
    if not torch.equal(q.scale.half().float(), q.scale):
        raise ValueError("Q4_0 scales must be exact float16 values")
    n, k = q.codes.shape
    c = (q.codes.numpy() + 8).astype(np.uint8).reshape(n, k // GROUP, 2, 16)
    blocks = np.zeros((n, k // GROUP), Q4_0)
    blocks["scale"] = q.scale.numpy()
    blocks["codes"] = c[:, :, 0] | c[:, :, 1] << 4
    return blocks


def quantize_input(x):
    """The 8-bit input the kernel really sees, as exact float32 values (7 + 11 bits fit)."""
    x = _f32(x)
    blocks = np.zeros((x.shape[0], x.shape[1] // GROUP), Q8_0)
    _load().sb_quantize_q8_0(x.ctypes.data, blocks.ctypes.data, x.shape[1], x.shape[0])
    values = blocks["codes"].astype(np.float32) * blocks["scale"].astype(np.float32)[..., None]
    return torch.from_numpy(values.reshape(x.shape))


def reference(x, q):
    """Exact answer and rounding limit for these kernels.

    From the source (b13743): the 32 products in a block are added in integers, which is exact.
    Only adding up blocks happens in float32. So a term passes through at most 3 roundings of its
    own (two scales, one multiply), one addition per block, and 7 to combine 8 vector lanes.
    """
    return exact_matmul(quantize_input(x), q, roundings=x.shape[1] // GROUP + 10)


def make_buffers(x, q, threads=1):
    """The memory a matmul overwrites: output, repacked weights, and quantized-input workspace."""
    (batch, k), out = x.shape, q.codes.shape[0]
    work = batch * k // GROUP * Q8_0.itemsize + 256 * (threads + 1) + 4096
    packed = out * k // GROUP * Q4_0.itemsize
    return [torch.zeros(batch, out), torch.zeros(packed, dtype=torch.uint8),
            torch.zeros(work, dtype=torch.uint8)]


def int4_matmul(x, q, path="repack", threads=1, buffers=None):
    """Run the real kernel. `buffers` (from make_buffers) sets the old memory contents."""
    xs, blocks = _f32(x), encode(q)
    if xs.shape[1] != q.codes.shape[1]:
        raise ValueError(f"input has {xs.shape[1]} columns, weights have {q.codes.shape[1]}")
    y, packed, work = buffers or make_buffers(x, q, threads)
    status = _load().sb_mul_mat(PATHS[path], threads, xs.shape[1], len(blocks), len(xs),
                                blocks.ctypes.data, xs.ctypes.data, y.data_ptr(),
                                packed.data_ptr(), work.data_ptr(), work.numel())
    if status:
        raise RuntimeError(f"llama.cpp {path}: {ERRORS[status]}")
    return y
