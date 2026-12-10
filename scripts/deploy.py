"""Step 3: query one generator checkpoint at any budgets, evaluate, and optionally save a physically compressed model.

    python scripts/deploy.py --model NousResearch/Llama-2-7b-hf --work work/llama2-7b --budgets 0.9 0.85 0.8 0.75 0.7
    python scripts/deploy.py ... --budgets 0.85 --search 20                  # optional '+search' refinement (20 evaluations)
    python scripts/deploy.py ... --budgets 0.85 --save work/llama2-7b/c085   # compressed model (real smaller weights)
    python scripts/deploy.py ... --latency --budgets 0.83                    # latency budget: 1 / 0.83 = 1.2x target prefill speedup

Per budget: 128 generator samples -> verifier top 4 -> lowest calibration energy among them and the exact-DP architecture.
Prints the WikiText-2 test PPL and writes <work>/deployed[_lat]_s<seed>.json.
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flowarch import compact, deploy, latency, model as M, space  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tokenizer", default=None)
ap.add_argument("--work", required=True)
ap.add_argument("--seed", type=int, default=0, help="generator checkpoint seed")
ap.add_argument("--budgets", type=float, nargs="+", required=True)
ap.add_argument("--latency", action="store_true")
ap.add_argument("--search", type=int, default=0, help="extra search evaluations from the deployed architecture (paper: 20)")
ap.add_argument("--no-ppl", action="store_true")
ap.add_argument("--n-test", type=int, default=None, help="evaluate PPL on the first n test chunks only")
ap.add_argument("--save", default=None, help="save the compressed model of the LAST budget here")
a = ap.parse_args()

sfx = "_lat" if a.latency else ""
tok, model = M.load_model(a.model, a.tokenizer)
ct = json.load(open(f"{a.work}/latency_table.json"))["cost"] if a.latency else None
S = space.build(model, tok, f"{a.work}/cache", cost_table=ct, n_test=a.n_test)
D, gen, ver, meta = deploy.load_checkpoint(f"{a.work}/generator{sfx}_s{a.seed}.pt", S)
res = {}
for c in a.budgets:
    arch, E, info = deploy.deploy(S, D, gen, ver, c, seed=11 + a.seed)
    row = {"budget": c, "E": round(E, 5), **info}
    if a.search:
        arch, E, used = deploy.search(S, arch, c, 4 + a.search, random.Random(13 + 100 * a.seed + int(c * 1000)), e0=E, used0=4)
        row.update(E_search=round(E, 5), search_evals=round(used - 4, 1))
    row.update(S.ev(arch, f"budget {c:.3f}", ppl=not a.no_ppl))
    res[f"{c:.3f}"] = row
    json.dump(res, open(f"{a.work}/deployed{sfx}_s{a.seed}.json", "w"), indent=1)

print("\nbudget | cost  | energy  | WikiText-2 PPL | attn dropped | FFN removed | from DP | query s")
for k, r in res.items():
    print(f"{r['budget']:.3f}  | {r['cost']:.3f} | {r.get('E_search', r['E']):.5f} | {r['pplfull'] if r['pplfull'] else '-':>14} | "
          f"{r['attn_dropped']:>12} | {r['ffn_removed']:>11} | {str(r['from_dp']):>7} | {r['query_s']}")

if a.save:
    arch = list(zip(res[f"{a.budgets[-1]:.3f}"]["k_per_layer"], res[f"{a.budgets[-1]:.3f}"]["r_per_layer"],
                    map(bool, res[f"{a.budgets[-1]:.3f}"]["attn_per_layer"])))
    dense_ms = latency.prefill_ms(model, tok, S.dev)
    dense_p = compact.block_params(model)
    specs = compact.materialize(S, arch)
    ms = latency.prefill_ms(model, tok, S.dev)
    ppl = M.perplexity(model, S.tall, S.dev) if not a.no_ppl else None
    compact.save(model, specs, a.save, a.model, a.tokenizer)
    print(f"\ncompressed model -> {a.save}: block parameters {compact.block_params(model) / dense_p:.3f} of dense (incl. alignment padding), "
          f"prefill speedup {dense_ms / ms:.2f}x (4 x 512), PPL {ppl if ppl is None else round(ppl, 3)}")
