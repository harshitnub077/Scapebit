# ScapeBit

[![test](https://github.com/harshitnub077/Scapebit/actions/workflows/test.yml/badge.svg)](https://github.com/harshitnub077/Scapebit/actions/workflows/test.yml)

**Quantization is the scapegoat. Find the real culprit.**

ScapeBit tells real quantization loss apart from bugs in low-bit LLM kernels.

When a 4-bit model gives worse answers, people usually blame quantization. Sometimes the cause is a
bug: a scale in the wrong place, a layout read the wrong way, old data left in a padded buffer.
Low-bit models are expected to be slightly wrong, so these bugs are easy to miss.

## See it work

Here we break one scale out of 1,024 on purpose and run a real PyTorch kernel. Comparing with the
original model shows almost nothing. ScapeBit flags it.

```python
import torch
from scapebit import check, exact_matmul, quantize_int4
from scapebit.targets.torch_cpu import int4_matmul

g = torch.Generator().manual_seed(0)
w = torch.randn(32, 1024, generator=g) * 0.02
x = torch.randn(4, 1024, generator=g)
q = quantize_int4(w, group=32)
reference = exact_matmul(x, q)              # exact answer for these 4-bit weights, and its limit

def report(name):
    y = int4_matmul(x, q)
    loss = (y - x @ w.T).norm() / (x @ w.T).norm()
    print(f"{name}: {loss:.1%} from the original model | {check(y, *reference)}")

report("correct")
q.scale[5, 3] *= 1.25                       # the kernel now reads one wrong scale
report("one bug")
```

```text
correct: 8.4% from the original model | ok: 0/128 outside the limit, worst 0.000827x
one bug: 8.5% from the original model | SUSPECT: 4/128 outside the limit, worst 25.1x
```

(Output from an Apple M3. The last digits can differ on other CPUs.)

## How it works

```mermaid
flowchart LR
    W[Original weights] -->|quantizer| C[4-bit codes and scales]
    C -->|packer| K[Real kernel]
    C --> E[Exact math in float64]
    K --> D{Error within the<br/>rounding limit?}
    E --> D
    D -->|yes| O[ok]
    D -->|no| S[SUSPECT]
```

1. **Exact reference.** Compare the kernel with exact math on the *same low-bit codes*, not with the
   original model. Quantization loss cancels out. What remains is rounding error, which has a
   provable limit. Anything above the limit is suspect.
2. **Dirty memory.** Run the kernel with old data in its buffers. The answer must not change.
   Ordinary tests use fresh, zeroed buffers and cannot see this kind of bug.
3. **Error split.** Report quantization error and kernel error separately for each layer.

The focus is on **hand-offs**: the points where a quantizer, a packer, a kernel and a serving engine
must agree on a layout.

## Results so far

Random weights and inputs, swept over many shapes. "Worst error" is a share of the rounding limit, so
anything above 1 is suspect.

| Kernel | CPU | Path or type | Cases | Suspect | Worst error |
|---|---|---|---|---|---|
| PyTorch 2.16.0 INT4 | x86, AVX512 | float32 | 180 | 0 | 0.03 |
| | | float16 | 180 | 0 | 0.95 |
| | | bfloat16 | 180 | 0 | 0.98 |
| PyTorch 2.16.0 INT4 | Apple M3 | float32 | 180 | 0 | 0.04 |
| | | float16 | 180 | 0 | 0.95 |
| | | **bfloat16** | 180 | **173** | **1.94** |
| llama.cpp b13743 Q4_0 | Apple M3 | repack (default) | 288 | 0 | 0.05 |
| | | vecdot (plain layout) | 504 | 0 | 0.07 |

For 16-bit outputs, clean errors close to 1 are normal: rounding the result to 16 bits uses up most
of the limit. Every case is in [`results/`](results).

### Finding: PyTorch truncates bfloat16 on ARM

On ARM, PyTorch's INT4 CPU kernel cuts bfloat16 results off instead of rounding them to nearest. The
error is always toward zero, about 0.3% on average, so it does not average out. The same kernel
rounds correctly for float16.

```bash
python repro/pytorch_int4_bf16_truncation.py    # needs only PyTorch
```

The cause was confirmed in the kernel's source and reproduced without ScapeBit. It has not been
reported to PyTorch yet, and its effect on a real model's accuracy has not been measured.

### Checks on the tool itself

A clean result means little unless the tool can fail. The tests break real kernels' inputs on purpose:

- **PyTorch:** one wrong scale is caught. On ARM this check cannot cover bfloat16, because of the
  finding above.
- **llama.cpp:** a wrong scale, scales swapped between two rows, swapped nibbles and a single code
  off by one are each caught on both paths, and old memory makes no difference.

## Try it

You need Python 3.10 or newer. No GPU is needed.

```bash
git clone https://github.com/harshitnub077/Scapebit.git
cd Scapebit
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
scapebit --out results/my_torch_run.json
```

`scapebit` exits with 1 if any case is suspect. On ARM that is expected for PyTorch, because of the
finding above.

The llama.cpp target also needs CMake and a C++ compiler. This downloads and builds one pinned
version. Its tests are skipped until you do.

```bash
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build -j --target scapebit_ggml
scapebit --target llama_cpp --out results/my_llama_cpp_run.json
```

The llama.cpp build has been tried on macOS only. Its adapter does not support Windows.

## Limits

- **Suspect is not proof.** It means rounding cannot explain the error under the stated assumptions.
  Read the kernel's source and check its accumulator precision before calling it a bug.
- **Small errors can hide.** The limit is a worst case, so it is loosest on wide layers. When a
  kernel's source allows a tighter limit, as in llama.cpp, the adapter uses it.
- **Coverage is narrow.** So far: INT4 matrix multiplication on CPU, with random data. No GPU
  kernels, no Metal, and no full models.
- **Not every path ran.** llama.cpp's llamafile kernels are not compiled in on the M3, so they are
  untested here.
- The vLLM example in `tests/test_state.py` is a simulation. It does not run vLLM.

## Project layout

| Path | What it holds |
|---|---|
| [`src/scapebit/reference.py`](src/scapebit/reference.py) | Exact reference, rounding limit, error split |
| [`src/scapebit/state.py`](src/scapebit/state.py) | Dirty-memory test |
| [`src/scapebit/targets/`](src/scapebit/targets) | One adapter per real kernel |
| [`native/`](native) | Pinned llama.cpp build and its small C wrapper |
| [`repro/`](repro) | Standalone scripts, one per finding |
| [`results/`](results) | Every sweep, with versions and CPU |

## Status and plan

This is an early research prototype. Next come GPU kernels and reproducing known bugs from vLLM and
others. See the [roadmap](docs/ROADMAP.md), the [research plan](docs/research-plan.md) and the
[known bugs](docs/known_bugs.csv) collected so far.
