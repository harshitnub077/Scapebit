# Project guide for Claude Code

## Goal
Research project aiming at a systems or ML conference paper: find bugs in low-bit LLM inference that
people mistake for quantization loss. The owner is learning CUDA and GPU kernels through this work,
so explain kernel code and design choices as you go.

Focus on **hand-offs** between quantizer, packer, kernel and serving engine. Verifying single kernels
is already well covered (TensorLean, Revolta). See `docs/research-plan.md`.

## Commands
- Install: `pip install -e ".[dev]"`
- Build the llama.cpp target: `cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release && cmake --build native/build -j --target scapebit_ggml`
- Test: `pytest -q` (llama.cpp tests are skipped until that target is built)
- Lint: `ruff check .`
- Sweep: `scapebit --out results/torch_cpu.json`, or `scapebit --target llama_cpp --out results/llama_cpp_q4_0.json`

## Layout
- `src/scapebit/reference.py`: exact reference, rounding limit, error split
- `src/scapebit/state.py`: dirty-memory test
- `src/scapebit/targets/`: one adapter per real kernel
- `native/`: pinned llama.cpp build and the C wrapper its adapter calls
- `docs/ROADMAP.md`: what to do next. Tick items off as they finish.

## Research rules
1. A "suspect" is not a bug. Before calling it one: read the kernel source, confirm its accumulator
   and output precision, rule out unsupported inputs, and reproduce it in a script without this package.
2. Never loosen a limit just to make a case pass. Justify any change from the kernel's source.
3. Every new target needs a clean run AND a positive control: inject one bug and show it is caught.
4. Label simulations as simulations. Never present one as a result about a real library.
5. Record library version, commit, GPU or CPU, driver and seed with every result.
6. Report negative results. Do not drop cases that look bad for the project.
7. Do not cite a paper from memory or from an abstract alone. `known_bugs.csv` has a `read_level`
   column; read an issue in full before using it as evidence.
8. Do not open issues or pull requests, or contact anyone, without the owner's explicit approval of
   the exact text. If a bug could be a security problem, report it privately.

## Next task
Add a second target. Ask the owner which GPU they have.
- NVIDIA GPU: bitsandbytes 4-bit linear layers.
- No GPU: llama.cpp Q4_0 on CPU.
