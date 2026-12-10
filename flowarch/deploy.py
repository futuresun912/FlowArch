"""Querying one trained generator at any budget, plus the optional '+search' refinement.

deploy(): 128 generator samples -> the verifier keeps its top 4 -> the deployed architecture is the one with the lowest calibration
energy among those 4 and the exact-DP architecture (5 energy evaluations per budget).
search(): EvoPress-style (1 + lambda) evolution with multi-step selection, started from the deployed architecture ('+search', 20
full-energy-equivalent evaluations in the paper).
"""
import os
import time

import torch

from . import generator as GN
from .generator import Descriptor, Generator, Verifier


def uniq(archs):
    return list({tuple(map(tuple, a)): a for a in archs}.values())


def save_checkpoint(path, gen, ver, meta):
    torch.save({"generator": gen.state_dict(), "L": gen.L, "NF": gen.NF, "verifier": ver.state(), "meta": meta}, path)


def load_checkpoint(path, S):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    D = Descriptor(S)
    gen = Generator(ck["L"], ck["NF"]).to(S.dev)
    gen.load_state_dict(ck["generator"])
    gen.eval()
    ver = Verifier(S, D, state=ck["verifier"])
    return D, gen, ver, ck.get("meta", {})


def deploy(S, D, gen, ver, c, n=128, top=4, seed=11, with_dp=True):
    """Returns (architecture, its energy, info). seed = 11 + generator seed reproduces the paper's runs."""
    t0 = time.time()
    cand = uniq(GN.sample(D, gen, c, n, seed=seed))
    p = ver(cand, c)
    pick = [cand[i] for i in sorted(range(len(cand)), key=lambda i: p[i])[:top]]
    if with_dp:
        pick.append(S.dp(c))
    E = [S.true_kl([tuple(x) for x in a]) for a in pick]
    i = min(range(len(pick)), key=lambda j: E[j])                        # ties keep the generator candidate
    info = {"n_unique": len(cand), "energies": [round(e, 5) for e in E], "from_dp": with_dp and i == len(pick) - 1,
            "query_s": round(time.time() - t0, 1)}
    return [tuple(x) for x in pick[i]], E[i], info


def search(S, start, c, budget, rng, lam=16, e0=None, used0=0.0):
    """(1 + lambda) evolution: per generation lambda budget-preserving offspring are scored on 2 of the 16 search sequences, the best
    4 on 8 sequences, the best one gets the true energy and replaces the parent if better. Cost in full-energy equivalents: 5 per
    generation. Returns (arch, E, used)."""
    S2, S8 = (S.calsr[:2], S.lp_s[:2]), (S.calsr[:8], S.lp_s[:8])

    def kl(a, s):
        S.set_arch(a)
        v = S.kl_on(*s)
        S.reset()
        return v

    par = [tuple(x) for x in start]
    if e0 is None:
        ep, used = S.true_kl(par), used0 + 1
    else:
        ep, used = e0, used0
    while used + 5 <= budget:
        kids = {}
        for _ in range(lam * 20):
            a = S.propose(par, c, rng)
            if a is not None:
                kids[tuple(map(tuple, a))] = None
            if len(kids) >= lam:
                break
        kids.pop(tuple(map(tuple, par)), None)
        if not kids:
            break
        kids = [list(map(tuple, k)) for k in kids]
        s1 = sorted(kids, key=lambda a: kl(a, S2))[:4]
        s2 = min(s1, key=lambda a: kl(a, S8))
        e = S.true_kl(s2)
        used += len(kids) * 2 / 16 + len(s1) * 8 / 16 + 1
        if e < ep:
            par, ep = s2, e
    return par, ep, used
