# Not quantization error: finding hidden bugs in low-bit LLM inference

This replaces the energy topic as the main recommendation. The energy topic is now the first backup.

## The idea

When a 4-bit or 8-bit model gives worse answers, people usually blame quantization. Sometimes the real cause is a bug: a scale in the wrong place, a padded column holding old data, a layout that one kernel writes and another reads differently. Low-bit models are expected to be slightly wrong, so these bugs are easy to miss.

The project builds a tool that separates the two. It tests the **seams**, meaning the hand-offs between quantizer, packer, GPU kernel and serving engine, rather than each kernel alone.

## Evidence that the problem is real

- [vLLM #48898](https://github.com/vllm-project/vllm/issues/48898): an NVFP4 path scored 0.00 on GSM8K, against 0.887 for the original model. A padded scale column held stale memory. Isolated kernel tests passed because they always used freshly zeroed buffers.
- [vLLM #47847](https://github.com/vllm-project/vllm/issues/47847): FP8 KV cache, speculative decoding and a sliding window together silently corrupted output. The controls that removed one of these were clean.
- [vLLM #42118](https://github.com/vllm-project/vllm/issues/42118) (search excerpt only): a missing scale re-layout for one MXFP4 path produced garbage output.

## What is taken, and what looks open

| Work | Covers | Leaves open |
|---|---|---|
| [TensorLean 2026](https://arxiv.org/abs/2612.05654) | Formal proofs of single kernels; 66 new bugs in FlashAttention, DeepGEMM and Liger | Chains of kernels, listed as future work |
| [Revolta 2026](https://arxiv.org/abs/2612.14258) | Kernel checks across three chip families | Rounding, precision-reducing quantization, multi-kernel hand-offs |
| [Ekka, ICML 2026](https://openreview.net/forum?id=35GKHwXUmY) | Diagnoses a silent error once someone notices it | Finding errors before users do; low-bit reference |
| [Chen 2026](https://arxiv.org/abs/2609.00363) | INT8 linear kernels in vLLM, injected faults only | Real bugs, 4-bit, KV cache, attention |
| [Contract verifier 2026](https://arxiv.org/abs/2608.12700) | AI-written kernels, 12 checks | Production low-bit pipelines |

These papers were read as summaries or excerpts. Read TensorLean, Ekka and Chen in full before writing any code.

**Do not pitch this as "verifying GPU kernels".** That is filling up quickly. Pitch the seams and the low-bit reference.

## Three new pieces

1. **A reference that ignores quantization error.** Compare the kernel with exact math on the same low-bit codes, not with the original model. Any gap beyond a proven rounding bound is a bug.
2. **Dirty-state testing.** Fill buffers with old data, use awkward shapes, reuse memory, and combine features such as FP8 KV cache with speculative decoding. A shape that appears only on 8 GPUs can often be imitated on one.
3. **Blame splitting.** For a given accuracy drop, report how much comes from quantization and how much from a bug.

## Pilot (simulated, bugs injected by hand)

Share of 300 runs in which each check raised a flag:

| Injected bug | Compare with original model | Exact reference |
|---|---|---|
| None (false alarms) | 1.0% | 0.0% |
| Two scales swapped in one row | 2.0% | 100% |
| Scale rounded slightly | 1.3% | 100% |
| Last column dropped | 10.3% | 100% |
| Stale last scale | 38.3% | 100% |
| One pair of weights swapped | 65.0% | 100% |
| All scales shifted | 100% | 100% |

This shows the principle only. Real kernel tests often compare against dequantized weights, which is a stronger check than the middle column. Reproduce with the tests in `tests/test_reference.py`.

## Plan with stop rules

| When | Work | Continue only if |
|---|---|---|
| Weeks 1–3 | Learn CUDA basics. Read the INT4 and INT8 paths in llama.cpp, bitsandbytes and vLLM. Collect 30 past low-bit bugs. | At least half are seam bugs |
| Weeks 4–7 | Build the exact reference. Reproduce 5 known bugs on one GPU. | The tool catches at least 4 of 5 |
| Weeks 8–14 | Test current releases. Report bugs and send fixes. | At least 3 new bugs confirmed by maintainers |
| Months 4–6 | Add FP8 and NVFP4, blame splitting, baselines | Workshop paper and arXiv |
| Months 7–9 | Full evaluation and open-source release | Submit |

If week 14 yields no new bugs, publish the bug study as a smaller paper and move to a backup. The numbers are my targets, not published thresholds.

**Hardware:** INT4 and INT8 work can start on one consumer NVIDIA GPU. Native NVFP4 needs a Blackwell card, such as an RTX 50 series or a rented one.

**Conferences:** MLSys 2028 (deadline likely around October 2027, not announced) or ASPLOS 2028. ISSTA, ICSE and FSE also fit testing papers; their dates were not checked.

## What reviewers will ask

- **"How is this not TensorLean?"** It proves kernels correct under stated assumptions. This tests whether the surrounding system meets those assumptions.
- **"Are the bugs important?"** Report accuracy lost per bug and maintainer confirmations.
- **"Is the bound too loose or too tight?"** Report false alarms on known-good kernels across GPUs.
- **"Did you compare fairly?"** Include dequantized-reference tests, Ekka and each library's own tests as baselines.

## Backups

1. **Lower-energy low-bit kernels** by reordering and rounding weights. Higher risk: the gain may be too small. A short GPU energy test would decide it.
2. **A study of low-bit bugs only**, using the collected reports. Lower impact, but very likely to finish.

Coverage: papers and issues were read through automatic summaries or excerpts, so check exact numbers before citing them. DOI and retraction checks were not completed. A missing search result does not prove nobody is working on this.
