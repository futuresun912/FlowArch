# One Generator, Any Budget

**Conditional Architecture Generation for One-Shot LLM Compression** (AAAI 2027), code name **FlowArch**.

Lu Sun<sup>1,3</sup>, Motoki Shiga<sup>1,3</sup>, Jun Sakuma<sup>2,3</sup><br>
<sup>1</sup>Tohoku University, <sup>2</sup>Institute of Science Tokyo, <sup>3</sup>RIKEN AIP

Technical appendix (supplementary material): [`FlowArch_AAAI27_supplementary.pdf`](FlowArch_AAAI27_supplementary.pdf)

FlowArch trains **one budget-conditional generator** per backbone. Queried at any target budget, it returns a structured
compressed architecture (which attention sublayers to drop, how many FFN neuron groups to remove per layer, and the rank of a
low-rank repair of the removed FFN slice). It needs **no retraining per budget** and **no fine-tuning** of the LLM.

This repository holds the method code and three demo scripts. It is not the full experiment pipeline behind every table in the paper
(baseline drivers, ablations and table scripts are not included).

## Method in brief

| Component | What it does | Code |
|---|---|---|
| Search space | Per layer: attention kept / dropped; `k` of 64 FFN groups removed, least important first (`k = 64` removes the FFN sublayer); rank `r` of an activation-whitened low-rank repair of the removed FFN slice. Budget = fraction of transformer-block parameters kept, repair parameters included. | `flowarch/space.py` |
| Energy | `E(a) = KL(dense ‖ pruned)` on 16 × 512 WikiText-2 **train** tokens. The additive surrogate (single-layer KLs) gives an exact knapsack DP. | `flowarch/space.py` |
| Teachers | Per-budget search at 10 anchor budgets (0.575–0.95). Starts from the exact DP or the previous anchor's best, then runs true-energy local search, delayed-acceptance MCMC, and local search again. **Every architecture they score is training data.** | `flowarch/teachers.py` |
| Generator | Nested depth → width → rank MeanFlow, conditioned on a Fourier-embedded budget. Training uses SNIS (Gibbs) weights over the teacher logs plus a budget-smoothness prior. Sampling uses 3 average-velocity steps per level, followed by budget-exact projection (exact DP on descriptor distance). | `flowarch/generator.py` |
| Deployment | 128 samples → an MLP-ensemble verifier keeps 4 → the deployed architecture is the lowest-energy one among those 4 and the exact-DP architecture (**5 energy evaluations per budget**). Optional `+search`: about 20 EvoPress-style evaluations from it. | `flowarch/deploy.py` |
| Compressed model | Real smaller weights. FFN = two fused GEMMs plus the repair core; dropped sublayers become residual identities. | `flowarch/compact.py` |
| Latency budget | The same method with a measured per-option prefill-latency cost table in place of the parameter cost. | `flowarch/latency.py` |

## Installation

```bash
git clone https://github.com/futuresun912/FlowArch.git && cd FlowArch
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # or: pip install -e .
```

Requirements:
- **Hardware:** one CUDA GPU. 7B models in bf16 use about 40 GB during search; 13B models use about 60 GB.
- **Models:** Llama-2, Llama-3, Mistral and Qwen2 / Qwen2.5 layouts (`model.model.layers[i].{self_attn, mlp.{gate,up,down}_proj}`), with `intermediate_size` divisible by 64.
- **Data:** WikiText-2 is downloaded automatically through `datasets`.

## Quick smoke test (small model, minutes)

The `--quick` flags shrink the search and training (results are not meaningful) to check the installation end to end:

```bash
M=Qwen/Qwen2.5-0.5B; W=work/smoke
python scripts/build_teachers.py  --model $M --work $W --quick --anchors 0.9 0.8 0.7
python scripts/train_generator.py --model $M --work $W --iters 300 --verifier-steps 300
python scripts/deploy.py          --model $M --work $W --budgets 0.85 0.75 --n-test 32
```

## Demo 1: compress Llama-2-7B at one budget

```bash
M=NousResearch/Llama-2-7b-hf; W=work/llama2-7b
python scripts/build_teachers.py  --model $M --work $W            # once per backbone: ~1.5-2 h for a 7B model
python scripts/train_generator.py --model $M --work $W --seed 0   # ~3 min
python scripts/deploy.py          --model $M --work $W --budgets 0.85 --save $W/compressed-0.85
```

`deploy.py` prints the deployed architecture's calibration energy, its WikiText-2 test perplexity (full test set, 512-token chunks,
bf16), how many attention / FFN sublayers it removed, and the query time. With `--save` it also builds the physically compressed model
and reports its block-parameter fraction and measured prefill speedup (batch 4 × 512). Reload it with:

```python
from flowarch import compact
tok, model = compact.load("work/llama2-7b/compressed-0.85")   # a regular HF model with compressed blocks
```

## Demo 2: many budgets from one checkpoint

The same generator checkpoint serves every budget. Each query takes about 20–30 s (5 energy evaluations):

```bash
python scripts/deploy.py --model $M --work $W --budgets 0.9 0.85 0.8 0.75 0.7 0.65
python scripts/deploy.py --model $M --work $W --budgets 0.85 --search 20     # optional '+search' refinement
```

## Demo 3: latency budget

Add `--latency` to all three steps. The first step times every per-layer option in deployed form on an idle GPU and stores
`latency_table.json`; budgets then mean *fraction of dense prefill latency* (0.83 targets a 1.2× prefill speedup):

```bash
python scripts/build_teachers.py  --model $M --work $W --latency
python scripts/train_generator.py --model $M --work $W --latency
python scripts/deploy.py          --model $M --work $W --latency --budgets 0.91 0.83 0.77 --save $W/compressed-lat-0.83
```

## Python API

```python
from flowarch import model as M, space, deploy
tok, llm = M.load_model("NousResearch/Llama-2-7b-hf")
S = space.build(llm, tok, "work/llama2-7b/cache")                    # caches: grouping, repair factors, sensitivities
D, gen, ver, _ = deploy.load_checkpoint("work/llama2-7b/generator_s0.pt", S)
arch, E, info = deploy.deploy(S, D, gen, ver, c=0.85)                # [(k, r, drop_attn) per layer]
print(S.ev(arch)["pplfull"])                                         # WikiText-2 test PPL of the masked model
S.set_arch(arch)                                                     # or install it in place (masked form); S.reset() undoes it
```

## Reference results (paper)

WikiText-2 test perplexity of the deployed model (mean ± std over 3 generator seeds; bf16, 512-token chunks). One generator per
backbone serves all budgets:

| budget | Llama-2-7B | Mistral-7B | Llama-3-8B | Qwen2.5-7B | Llama-2-13B |
|---|---|---|---|---|---|
| 0.90 | 7.81 ± 0.00 | 7.38 ± 0.01 | 9.47 ± 0.03 | 9.32 ± 0.02 | 6.90 ± 0.02 |
| 0.85 | 8.36 ± 0.01 | 7.81 ± 0.00 | 10.47 ± 0.02 | 10.02 ± 0.01 | 7.20 ± 0.01 |
| 0.80 | 9.07 ± 0.06 | 8.44 ± 0.03 | 11.68 ± 0.04 | 10.44 ± 0.04 | 7.72 ± 0.02 |
| 0.75 | 9.91 ± 0.01 | 9.19 ± 0.01 | 13.07 ± 0.04 | 11.11 ± 0.05 | 8.19 ± 0.01 |
| 0.70 | 11.15 ± 0.11 | 10.14 ± 0.03 | 14.80 ± 0.09 | 11.95 ± 0.06 | 8.92 ± 0.03 |
| 0.65 | 12.86 ± 0.32 | 11.59 ± 0.35 | 17.31 ± 0.49 | 12.99 ± 0.02 | 9.91 ± 0.04 |

GPU kernels and library versions differ between machines, so a re-run reproduces these numbers within roughly the seed spread rather
than bit-exactly (see *Verification* below). For the comparison with baselines, accuracy and speed, see the paper.

## Verification of this release

This code was checked against the research pipeline that produced the paper's numbers (Llama-2-7B, budget 0.85; generator seeds 0 / 1):
see `VERIFICATION.md`.

## Repository layout

```
flowarch/        method code: model.py, space.py, teachers.py, generator.py, deploy.py, compact.py, latency.py
scripts/         build_teachers.py -> train_generator.py -> deploy.py
requirements.txt, pyproject.toml
```

## Citation

```bibtex
@inproceedings{sun2027onegenerator,
  title     = {One Generator, Any Budget: Conditional Architecture Generation for One-Shot {LLM} Compression},
  author    = {Sun, Lu and Shiga, Motoki and Sakuma, Jun},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
