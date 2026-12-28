# ScapeBit

**Quantization is the scapegoat. Find the real culprit.**

ScapeBit tells real quantization loss apart from bugs in low-bit LLM kernels.

When a 4-bit model gives worse answers, people usually blame quantization. Sometimes the cause is a
bug, such as a scale in the wrong place or old data left in a padded buffer. This project separates
the two.

**Status:** early prototype. It covers INT4 matrix multiplication on CPU. No new bugs found yet.

## How it works

1. **Exact reference.** Compare a kernel with exact math on the *same low-bit codes*, not with the
   original model. What remains is rounding error, which has a provable limit. Anything above the
   limit is suspect.
2. **Dirty memory.** Run the kernel with old data in its buffers. The answer must not change.
3. **Error split.** Report quantization error and implementation error separately for each layer.

## Try it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
scapebit --out results/torch_cpu.json
```

No GPU is needed.

## First result

PyTorch's INT4 CPU kernel (`_weight_int4pack_mm_for_cpu`), version 2.16.0 on an AVX512 CPU:

| Data type | Cases | Suspect | Worst error, as a share of the limit |
|---|---|---|---|
| float32 | 180 | 0 | 0.03 |
| bfloat16 | 180 | 0 | 0.98 |
| float16 | 180 | 0 | 0.96 |

Clean in every case tried. For the two 16-bit types, errors close to 1 are expected: rounding the
result to 16 bits uses up most of the limit. A test also confirms that one wrong scale is caught on
this kernel.

## Limits

- "Suspect" means rounding cannot explain the error under the stated assumptions. It is a lead, not
  proof of a bug. Check the kernel's documented behavior and accumulator precision first.
- The limit is a worst case, so small errors can hide below it, mainly on wide layers.
- The vLLM example in `tests/test_state.py` is a simulation. It does not run vLLM.

Plan: [roadmap](docs/ROADMAP.md), [research plan](docs/research-plan.md),
[known bugs](docs/known_bugs.csv).
