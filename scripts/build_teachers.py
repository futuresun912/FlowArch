"""Step 1 (once per backbone): repair factors, sensitivities and the per-anchor search teachers.

    python scripts/build_teachers.py --model NousResearch/Llama-2-7b-hf --work work/llama2-7b
    python scripts/build_teachers.py --model NousResearch/Llama-2-7b-hf --work work/llama2-7b --latency   # latency budget

Writes <work>/cache/ (grouping, repair factors, sensitivities) and <work>/teachers[_lat].json. Resumable. Llama-2-7B on one 96 GB
GPU: ~40 min for the caches (once) + ~60 min for the 10 teachers (~4k energy evaluations); 13B models take longer. With --latency the per-option latency table is measured
first (idle GPU) and saved to <work>/latency_table.json.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flowarch import latency, model as M, space, teachers  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tokenizer", default=None)
ap.add_argument("--work", required=True)
ap.add_argument("--latency", action="store_true", help="measured prefill-latency budget instead of the parameter budget")
ap.add_argument("--anchors", type=float, nargs="+", default=None)
ap.add_argument("--quick", action="store_true", help="tiny search settings (smoke test only)")
a = ap.parse_args()
os.makedirs(a.work, exist_ok=True)

tok, model = M.load_model(a.model, a.tokenizer)
ct = None
if a.latency:
    tf = f"{a.work}/latency_table.json"
    if not os.path.exists(tf):
        S0 = space.build(model, tok, f"{a.work}/cache")
        tab = latency.cost_table(S0)
        json.dump(tab, open(tf, "w"), indent=1)
        print("latency table:", len(tab["cost"]), "options; dense", round(tab["dense_ms"], 1), "ms")
        del S0
    ct = json.load(open(tf))["cost"]
S = space.build(model, tok, f"{a.work}/cache", cost_table=ct, n_test=32 if a.quick else None)
anchors = a.anchors or (teachers.LAT_ANCHORS if a.latency else teachers.ANCHORS)
kw = dict(E_ls=12, patience=2, mc_steps=6, thin=3) if a.quick else {}
T = teachers.build(S, f"{a.work}/teachers{'_lat' if a.latency else ''}.json", anchors, **kw)
print("teachers:", len(T), "anchors;", sum(t["evals"] for t in T.values()), "energy evaluations;",
      round(sum(t["wall_s"] for t in T.values()) / 60, 1), "min")
