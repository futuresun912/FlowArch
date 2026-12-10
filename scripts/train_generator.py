"""Step 2: train the budget-conditional generator and the verifier on the teacher logs (~3 min on one GPU).

    python scripts/train_generator.py --model NousResearch/Llama-2-7b-hf --work work/llama2-7b --seed 0

Writes <work>/generator[_lat]_s<seed>.pt (one checkpoint serves every budget).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flowarch import deploy, generator as GN, model as M, space  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tokenizer", default=None)
ap.add_argument("--work", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--latency", action="store_true")
ap.add_argument("--iters", type=int, default=16000)
ap.add_argument("--verifier-steps", type=int, default=3000)
a = ap.parse_args()

sfx = "_lat" if a.latency else ""
tok, model = M.load_model(a.model, a.tokenizer)
ct = json.load(open(f"{a.work}/latency_table.json"))["cost"] if a.latency else None
S = space.build(model, tok, f"{a.work}/cache", cost_table=ct, n_test=1)
T = json.load(open(f"{a.work}/teachers{sfx}.json"))
D = GN.Descriptor(S)
X, C, W = GN.dataset(D, T)
print(f"training data: {len(X)} teacher-scored architectures at {len(T)} anchors")
ver = GN.Verifier(S, D, T, steps=a.verifier_steps)
gen, secs = GN.train(D, X, C, W, S.dev, iters=a.iters, seed=a.seed)
out = f"{a.work}/generator{sfx}_s{a.seed}.pt"
deploy.save_checkpoint(out, gen, ver, {"model": a.model, "seed": a.seed, "latency": a.latency, "train_s": secs, "anchors": sorted(T)})
print(f"generator trained in {secs} s -> {out}")
