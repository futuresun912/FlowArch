# Verification of this release

This code is a cleaned-up extraction of the research pipeline that produced the paper's FlowArch results. The checks below compare the
two directly. Hardware: one NVIDIA RTX PRO 6000 Blackwell (96 GB). Software: torch 2.11, transformers 5.14, datasets 5.0.

## 1. Same caches as the research pipeline (Llama-2-7B)

The release code rebuilt the FFN grouping, the whitened repair factors and the single-layer sensitivities from scratch:

| quantity | difference to the research pipeline |
|---|---|
| repair factors (layers 0 / 15 / 31, k = 4 / 24 / 48 / whole FFN) | 0.0 (bit-identical) |
| attention-drop sensitivities | 0.0 (bit-identical) |
| FFN sensitivities | median relative difference 0.18% (max 4.4%) |

The paper's Llama-2-7B sensitivities were computed with an older software stack, which explains the small FFN-sensitivity drift.

## 2. Same deployed models from the paper's teacher logs (Llama-2-7B)

We trained the generator with the release code on the paper's teacher logs and deployed it with `scripts/deploy.py` (WikiText-2 test
PPL, full test set):

| budget | generator seed | release | paper |
|---|---|---|---|
| 0.85 | 0 | 8.372 | 8.376 |
| 0.85 | 1 | 8.351 | 8.355 |
| 0.75 | 0 | 9.935 | 9.916 |
| 0.75 | 1 | 9.900 | 9.907 |

Generator training took 170-173 s per seed, and each budget query took 27-30 s.

## 3. Fresh installation

On a clean virtualenv with the newest packages (torch 2.15, transformers 5.27, datasets 5.2, accelerate 1.16), the README smoke test
(Qwen2.5-0.5B, `--quick`) ran end to end. A Qwen2.5-3B smoke run checked the remaining features:
- the compressed-model export: its PPL equals the masked model's (12.84 vs 12.846, bf16);
- save / `compact.load` round trip: identical PPL;
- the optional `--search` refinement;
- the latency-budget path (`--latency`).

## 4. End to end from scratch (Llama-2-7B)

Here the release code rebuilt everything, teachers included (10 anchors, 4,369 energy evaluations, 61 min), then trained the generator
(seed 0, 180 s) and deployed it:

| budget | release, from scratch | paper (mean +- std, 3 seeds) |
|---|---|---|
| 0.85 | 8.375 | 8.36 +- 0.01 |
| 0.75 | 9.787 | 9.91 +- 0.01 |

The teacher search is stochastic, so its trajectory differs from the paper's run (anchor energies are within a few percent, some lower,
some higher). The deployed models land at the paper's level. The compressed 0.75 model (`--save`) has PPL 9.788 and a 1.26x prefill
speedup (batch 4 x 512).

## 5. Latency budget (Llama-2-7B, idle GPU)

`latency.cost_table` measured 122 per-layer options. The dense architecture's predicted cost is 1.004 (should be 1.0). On 16 teacher
architectures, predicted latency fraction (sum of option costs) vs measured: max |error| 0.012, mean 0.005 (paper: <= 0.024). The
budget constraint therefore holds in measured prefill time.
