"""Measured-latency budget: a per-option prefill-latency cost table that replaces the parameter cost (the method is unchanged).

For every option o = (k, r, da) the uniform architecture [o] * L is timed in deployed form (compact.py kernels, prefill of a 4 x 512
batch, min of 5 runs), and
    cost(o) = (T_empty / L + (T([o] * L) - T_empty) / L) / T_dense,
so the dense architecture costs 1 when latency is additive. Check additivity on a few random architectures with check_additivity().
Weights are random during timing (GEMM time does not depend on values). Run on an otherwise idle GPU.
"""
import random
import time

import torch

from . import compact
from . import model as M


def _timer(S, batch=4, seqlen=512, seed=98, reps=5):
    ids = torch.cat(M.calib_seqs(S.tok, S.dev, n=batch, seqlen=seqlen, seed=seed), 0)

    @torch.no_grad()
    def prefill(specs):
        mods = compact._install(S.model, specs, align=128)
        for m in mods:
            if isinstance(m, compact.CompactFFN):
                for p in m.parameters():
                    p.normal_(0, 0.02)
        for _ in range(3):                                              # warm-up
            S.model(input_ids=ids, use_cache=False)
        ts = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t0 = time.time()
            S.model(input_ids=ids, use_cache=False)
            torch.cuda.synchronize()
            ts.append(time.time() - t0)
        S.reset()
        torch.cuda.empty_cache()
        return min(ts) * 1000
    return prefill


def cost_table(S, options=None, verbose=True):
    prefill = _timer(S)
    L = S.L
    dense = prefill(compact.layer_specs(S, [(0, 0, False)] * L))
    empty = prefill([(0, 0, 0, True)] * L)
    opts = options or sorted({(k, r if k else 0, bool(da)) for (k, r, da) in S.OPTS[0]})
    uni = {}
    for i, o in enumerate(opts):
        uni[f"{o[0]},{o[1]},{int(o[2])}"] = prefill(compact.layer_specs(S, [o] * L))
        if verbose and i % 20 == 19:
            print(f"  timed {i + 1}/{len(opts)} options", flush=True)
    dense = min(dense, uni.get("0,0,0", dense))                         # the dense architecture is also timed in the sweep
    cost = {k: (empty / L + (v - empty) / L) / dense for k, v in uni.items()}
    if "0,0,0" in cost and abs(L * cost["0,0,0"] - 1) > 0.05:
        print(f"WARNING: dense architecture costs {L * cost['0,0,0']:.3f} (expected 1.0): timings are unstable; re-measure on an idle GPU", flush=True)
    return {"dense_ms": dense, "empty_ms": empty, "uniform_ms": uni, "cost": cost}


def check_additivity(S, table, archs, n=16, seed=5):
    """predicted (sum of option costs) vs measured latency fraction on n architectures"""
    prefill = _timer(S)
    out = []
    for a in random.Random(seed).sample(archs, min(n, len(archs))):
        a = [(k, r if k else 0, bool(da)) for k, r, da in a]
        pred = sum(table["cost"][f"{k},{r},{int(d)}"] for k, r, d in a)
        out.append({"pred": round(pred, 4), "meas": round(prefill(compact.layer_specs(S, a)) / table["dense_ms"], 4)})
    return out


@torch.no_grad()
def prefill_ms(model, tok, dev, batch=4, seqlen=512, reps=5):
    """prefill time of `model` (any form) on a 4 x 512 batch, ms (min of reps)"""
    ids = torch.cat(M.calib_seqs(tok, dev, n=batch, seqlen=seqlen, seed=98), 0)
    model(input_ids=ids, use_cache=False)
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.time()
        model(input_ids=ids, use_cache=False)
        torch.cuda.synchronize()
        ts.append(time.time() - t0)
    return min(ts) * 1000
