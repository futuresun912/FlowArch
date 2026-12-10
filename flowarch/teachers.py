"""Per-budget search teachers at anchor budgets. Every architecture they score (with its true energy) becomes generator training data.

Recipe per anchor c (descending): start from the exact DP architecture or the continuation of the previous anchor's best (projected to
c), whichever has lower energy -> true-energy local search -> delayed-acceptance MCMC on p*(a | c) ~ exp(-E / T) -> local search from
the best MCMC sample.
"""
import json
import os
import random
import time

from .generator import Descriptor
from .space import log

ANCHORS = [0.95, 0.925, 0.875, 0.825, 0.775, 0.725, 0.675, 0.625, 0.60, 0.575]   # parameter budget
LAT_ANCHORS = [0.97, 0.93, 0.89, 0.85, 0.81, 0.77, 0.73, 0.70]                   # latency budget (fraction of dense prefill time)


def build(S, path, anchors=ANCHORS, E_ls=1200, patience=5, mc_steps=640, thin=80, tau=0.0025):
    """Builds (or resumes) the teacher log at `path` (JSON: anchor -> best archs, energies and every visited (arch, E))."""
    D = Descriptor(S)
    T = json.load(open(path)) if os.path.exists(path) else {}
    prev = None
    for c in anchors:
        k = f"{c:.3f}"
        if k in T:
            t = T[k]
            prev = t["archs"][min(range(len(t["energy"])), key=lambda i: t["energy"][i])]
            continue
        rng = random.Random(int(c * 1000) + 1)
        t0, n0, seen0 = time.time(), S.NEVAL[0], set(S.VIS)
        starts = [S.dp(c)] + ([D.project(D.Phi([tuple(x) for x in prev]), c)] if prev else [])
        es = [S.true_kl(a) for a in starts]
        i0 = min(range(len(starts)), key=lambda i: es[i])
        a_ls, e_ls, _, _ = S.local_search(starts[i0], c, rng, E=E_ls, patience=patience)
        samples, acc = S.mcmc(a_ls, e_ls, c, rng, steps_n=mc_steps, thin=thin, tau=tau, da=True)
        a2, e2, _, _ = S.local_search(min(samples, key=lambda s: s[1])[0], c, rng, E=E_ls, patience=patience)
        pool = {tuple(map(tuple, a)): e for a, e in [(a_ls, e_ls), (a2, e2)] + samples}
        vis = [[[list(x) for x in kk], v] for kk, v in S.VIS.items() if kk not in seen0]
        if not vis:                                                     # only revisited earlier anchors' architectures (tiny searches)
            vis = [[[list(x) for x in kk], v] for kk, v in pool.items()]
        T[k] = {"budget": c, "wall_s": round(time.time() - t0, 1), "evals": S.NEVAL[0] - n0, "start": ["DP", "continuation"][i0],
                "acc": acc, "archs": [[list(x) for x in a] for a in pool], "energy": list(pool.values()), "visited": vis}
        json.dump(T, open(path, "w"))
        prev = [list(x) for x in min(pool, key=pool.get)]
        log("teacher", k, "E_min", round(min(pool.values()), 5), "evals", T[k]["evals"], "visited", len(vis), "wall", T[k]["wall_s"], "s")
    return T


def best_of(t):
    return t["archs"][min(range(len(t["energy"])), key=lambda i: t["energy"][i])]
