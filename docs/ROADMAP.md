# Roadmap

Work top to bottom. Each stage has a stop rule. The thresholds are our own targets.

## Stage 1: learn and collect (weeks 1-3)
- [x] Exact reference with a rounding limit
- [x] Dirty-memory test
- [x] First real target: PyTorch INT4 CPU kernel
- [ ] Read TensorLean (2612.05654), Ekka (ICML 2026) and Chen (2609.00363) in full; one page of notes each in `docs/notes/`
- [ ] Grow `docs/known_bugs.csv` to 30 past low-bit bugs, reading each issue in full
- [ ] Second target: bitsandbytes or llama.cpp

**Stop rule:** if fewer than half of the 30 are hand-off bugs, rethink the topic.

## Stage 2: reproduce (weeks 4-7)
- [ ] GPU targets (INT4 weight-only first, then FP8)
- [ ] Reproduce 5 known bugs at the affected version, one script each in `repro/`

**Stop rule:** the tool must catch at least 4 of the 5.

## Stage 3: find new bugs (weeks 8-14)
- [ ] Sweep current releases across shapes, dirty memory and feature combinations
- [ ] Report with a minimal script and, if possible, a fix

**Stop rule:** at least 3 new bugs confirmed by maintainers. Otherwise publish the bug study.

## Stage 4: the big question (months 4-9)
- [ ] How much of reported quantization loss is really bugs? Rerun well-known results against the exact reference
- [ ] Baselines: tests on dequantized weights, Ekka, each library's own tests
- [ ] Workshop paper, then full submission
