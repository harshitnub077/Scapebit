"""Dirty-state test: a kernel's answer must not depend on what was in memory before it ran.

Ordinary unit tests pass fresh, zeroed buffers, so they cannot see this kind of bug.
"""
import torch


def _fill(t, how, seed):
    if how == "zero":
        return t.zero_()
    if how == "nan" and t.is_floating_point():
        return t.fill_(float("nan"))
    raw = t.view(torch.uint8)
    if how == "ones":
        return raw.fill_(0xFF)
    g = torch.Generator(device=t.device).manual_seed(seed)
    return raw.copy_(torch.randint(0, 256, raw.shape, dtype=torch.uint8, device=t.device,
                                   generator=g))


def depends_on_stale_memory(run, make_buffers, fills=("nan", "ones", "random"), seed=0):
    """Return the fills that change the result; an empty list means none did.

    make_buffers() returns a list of contiguous tensors the kernel should fully overwrite.
    run(buffers) runs the kernel and returns its output. It must be deterministic.
    """
    def once(how):
        bufs = make_buffers()
        for i, b in enumerate(bufs):
            _fill(b, how, seed + i)
        return run(bufs).clone()

    clean = once("zero")
    if not torch.equal(clean, once("zero")):
        raise RuntimeError("the kernel is not deterministic, so this test cannot be trusted")
    return [how for how in fills if not torch.equal(clean, once(how))]
