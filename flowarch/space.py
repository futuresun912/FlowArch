"""The FlowArch search space, energy, exact DP and local moves.

Per layer l the option is a_l = (k, r, da):
  k   number of FFN groups removed (least important first; groups of I / G neurons, G = 64). k = G removes the whole FFN sublayer.
  r   rank of the activation-whitened low-rank repair of the REMOVED FFN slice (shared structure for gate / up / down); r = 0: no
      repair. Repair parameters are counted in the cost.
  da  drop the attention sublayer (True / False).
Budget c = fraction of transformer-block parameters kept (or, with cost_table, a measured per-option latency share; see latency.py).
Energy E(a) = KL(dense || pruned) on 16 x 512 WikiText-2 TRAIN tokens. Additive surrogate S(a) = sum of single-layer KLs.

build(model, tok, cache_dir) returns a namespace with: set_arch / reset (install an architecture in place), cost_of, true_kl, sur,
dp (exact multiple-choice knapsack on the surrogate), dp_score (same DP on any per-layer score), fill, propose, local_search,
mcmc (delayed-acceptance Metropolis), ev (energy + held-out KL + WikiText-2 PPL of an architecture).
"""
import json
import math
import os
import time
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import model as M

KG_DEF = [0, 4, 8, 12, 16, 20, 24, 32, 40, 48]     # removable FFN groups (+ G: whole FFN)
RS_DEF = [0, 16, 32, 64, 128, 256]                 # repair ranks
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def build(model, tok, cache_dir, G=64, n_search=16, n_test=None, cost_table=None, KG=KG_DEF, RS=RS_DEF, ranks=None, verbose=True):
    dev = model.model.embed_tokens.weight.device
    cfg = model.config
    layers = model.model.layers
    L, d, I = len(layers), cfg.hidden_size, cfg.intermediate_size
    assert I % G == 0, f"G={G} must divide intermediate_size={I}"
    os.makedirs(cache_dir, exist_ok=True)
    KG0 = list(KG)
    KG = KG0 + [G]
    RMAX = max(RS)
    cal32 = M.calib_seqs(tok, dev, n=32, seqlen=512, seed=7)        # grouping + repair statistics
    calkl = M.calib_seqs(tok, dev, n=8, seqlen=512, seed=23)        # sensitivities (+ first half of the search set)
    calho = M.calib_seqs(tok, dev, n=8, seqlen=512, seed=31)        # held-out KL
    calsr = calkl + (M.calib_seqs(tok, dev, n=n_search - 8, seqlen=512, seed=29) if n_search > 8 else [])
    tall = M.test_chunks(tok)
    if n_test:
        tall = tall[:n_test]
    WA, WF = M.block_param_weights(cfg)
    CD = L * (WA + WF)
    fwd = lambda x: M.logits(model, x)

    ORIG_MLP = [ly.mlp for ly in layers]
    ORIG_ATT = [ly.self_attn for ly in layers]

    class RepFFN(nn.Module):
        """FFN with k groups masked out, plus the rank-r repair of the masked slice."""
        def __init__(self, orig, keepmask, fac, r):
            super().__init__()
            self.orig, self.act, self.r = orig, orig.act_fn, r
            dt = orig.gate_proj.weight.dtype
            self.km = keepmask.to(dev, dt)
            self.fac = None if (fac is None or r == 0) else {n: (A[:r].to(dev, dt).contiguous(), B[:, :r].to(dev, dt).contiguous())
                                                             for n, (A, B) in fac.items()}

        def forward(self, x):
            o = self.orig
            y = o.down_proj(self.act(o.gate_proj(x)) * o.up_proj(x) * self.km)
            if self.fac is not None:
                (Ag, Bg), (Au, Bu), (Ad, Bd) = self.fac["g"], self.fac["u"], self.fac["d"]
                hb = self.act((x @ Ag.t()) @ Bg.t()) * ((x @ Au.t()) @ Bu.t())
                y = y + (hb @ Ad.t()) @ Bd.t()
            return y

    class LRFFN(nn.Module):
        """Whole FFN removed (k = G): only its rank-r surrogate runs; r = 0 deletes the sublayer."""
        def __init__(self, fac, r, dt):
            super().__init__()
            self.act = ORIG_MLP[0].act_fn
            self.fac = None if (fac is None or r == 0) else {n: (A[:r].to(dev, dt).contiguous(), B[:, :r].to(dev, dt).contiguous())
                                                             for n, (A, B) in fac.items()}

        def forward(self, x):
            if self.fac is None:
                return torch.zeros_like(x)
            (Ag, Bg), (Au, Bu), (Ad, Bd) = self.fac["g"], self.fac["u"], self.fac["d"]
            return (self.act((x @ Ag.t()) @ Bg.t()) * ((x @ Au.t()) @ Bu.t()) @ Ad.t()) @ Bd.t()

    class NoAttn(nn.Module):
        def forward(self, hidden_states, *a, **kw):
            return torch.zeros_like(hidden_states), None

    FAC = [dict() for _ in range(L)]                                    # FAC[l][k] = {"g"|"u"|"d": (A (RMAX, in), B (out, RMAX))}

    def keepmask(l, k):
        return GA[l] < G - k

    def set_arch(arch):
        for l, (k, r, da) in enumerate(arch):
            if k == 0:
                layers[l].mlp = ORIG_MLP[l]
            elif k == G:
                layers[l].mlp = LRFFN(FAC[l][G] if r else None, r, ORIG_MLP[l].gate_proj.weight.dtype)
            else:
                layers[l].mlp = RepFFN(ORIG_MLP[l], keepmask(l, k), FAC[l][k] if r else None, r)
            layers[l].self_attn = NoAttn() if da else ORIG_ATT[l]

    def reset():
        set_arch([(0, 0, False)] * L)

    torch.set_grad_enabled(False)

    # ---- FFN grouping (cached)
    gfile = f"{cache_dir}/grouping.pt"
    if os.path.exists(gfile):
        GA = torch.load(gfile).to(dev)
    else:
        GA = M.ffn_grouping(model, cal32, G)
        torch.save(GA.cpu(), gfile)
    NR = [{k: int((GA[l] >= G - k).sum()) for k in KG} for l in range(L)]   # neurons removed per (layer, k)

    def layer_cost(l, a):
        k, r, da = a
        if cost_table is not None:
            return cost_table[f"{k},{r if k else 0},{int(da)}"]
        return ((0 if da else WA) + (1 - k / G) * WF + (3 * r * (d + NR[l][k]) if (k and r) else 0)) / CD

    def cost_of(arch):
        return sum(layer_cost(l, a) for l, a in enumerate(arch))

    # ---- whitened repair factors (cached in fp16)
    def chol(C):
        C = C + 1e-2 * C.diagonal().mean() * torch.eye(C.shape[0], device=dev)
        Lc = torch.linalg.cholesky(C)
        return Lc, torch.linalg.solve_triangular(Lc, torch.eye(C.shape[0], device=dev), upper=False)

    def svd_fac(W, Lw, Lwi):
        U, S, Vt = torch.linalg.svd(W @ Lw, full_matrices=False)
        return ((S[:RMAX, None] * Vt[:RMAX]) @ Lwi).half().cpu(), U[:, :RMAX].half().cpu()

    fdir = f"{cache_dir}/factors"
    os.makedirs(fdir, exist_ok=True)
    for l in range(L):
        fp, fpf = f"{fdir}/L{l}.pt", f"{fdir}/L{l}_full.pt"
        if os.path.exists(fp) and os.path.exists(fpf):
            FAC[l] = torch.load(fp, weights_only=False)
            FAC[l][G] = torch.load(fpf, weights_only=False)
            continue
        mlp = ORIG_MLP[l]
        Wg, Wu, Wd = mlp.gate_proj.weight.float(), mlp.up_proj.weight.float(), mlp.down_proj.weight.float()
        st = {"xx": torch.zeros(d, d, device=dev), "hh": torch.zeros(I, I, device=dev), "n": 0}

        def px(m, a):
            v = a[0].reshape(-1, d).float()
            st["xx"] += v.t() @ v
            st["n"] += v.shape[0]

        def ph(m, a):
            v = a[0].reshape(-1, I).float()
            st["hh"] += v.t() @ v

        h1 = mlp.gate_proj.register_forward_pre_hook(px)
        h2 = mlp.down_proj.register_forward_pre_hook(ph)
        for x in cal32:
            fwd(x)
        h1.remove(); h2.remove()
        Cx, Ch_all = st["xx"] / st["n"], st["hh"] / st["n"]
        Lx, Lxi = chol(Cx)
        facl = {}
        for k in KG0[1:]:                                               # partial removal: factors of the removed slice
            rem = (GA[l] >= G - k).nonzero(as_tuple=True)[0]
            Lh, Lhi = chol(Ch_all[rem][:, rem])
            facl[k] = {"g": svd_fac(Wg[rem], Lx, Lxi), "u": svd_fac(Wu[rem], Lx, Lxi), "d": svd_fac(Wd[:, rem], Lh, Lhi)}
        Lh, Lhi = chol(Ch_all)                                          # whole FFN (k = G)
        full = {"g": svd_fac(Wg, Lx, Lxi), "u": svd_fac(Wu, Lx, Lxi), "d": svd_fac(Wd, Lh, Lhi)}
        torch.save(facl, fp); torch.save(full, fpf)
        FAC[l] = facl
        FAC[l][G] = full
        del st, Cx, Ch_all, Lx, Lxi, Lh, Lhi
        torch.cuda.empty_cache()
        if verbose and l % 8 == 7:
            log("repair factors, layer", l)

    # ---- energy: KL(dense || pruned)
    lp_k = [F.log_softmax(fwd(x), -1) for x in calkl]
    lp_s = [F.log_softmax(fwd(x), -1) for x in calsr]
    lp_h = [F.log_softmax(fwd(x), -1) for x in calho]

    def kl_on(seqs, lps):
        a = 0.0
        for x, t in zip(seqs, lps):
            s = F.log_softmax(fwd(x), -1)
            a += (t.exp() * (t - s)).sum(-1).mean().item()
        return a / len(seqs)

    NEVAL = [0]
    VIS = {}                                                            # every scored architecture -> energy (teacher logs)

    def key(arch):
        return tuple(tuple(a) for a in arch)

    def true_kl(arch):
        NEVAL[0] += 1
        set_arch(arch)
        v = kl_on(calsr, lp_s)
        reset()
        VIS[key(arch)] = v
        return v

    # ---- single-layer sensitivities (cached): sens[l, k, r] and att[l]
    sfile = f"{cache_dir}/sensitivities.json"
    if os.path.exists(sfile):
        s = json.load(open(sfile))
        sens, att = torch.tensor(s["sens"]), torch.tensor(s["att"])
    else:
        sens = torch.zeros(L, len(KG), len(RS))
        att = torch.zeros(L)
        for l in range(L):
            for j, k in enumerate(KG[1:], 1):
                for q, r in enumerate(RS):
                    a = [(0, 0, False)] * L
                    a[l] = (k, r, False)
                    set_arch(a)
                    sens[l, j, q] = kl_on(calkl, lp_k)
            a = [(0, 0, False)] * L
            a[l] = (0, 0, True)
            set_arch(a)
            att[l] = kl_on(calkl, lp_k)
            reset()
            if verbose and l % 4 == 3:
                log("sensitivities, layer", l)
        json.dump({"KG": KG, "RS": RS, "sens": sens.tolist(), "att": att.tolist()}, open(sfile, "w"))
    KI = {k: j for j, k in enumerate(KG)}
    RI = {r: q for q, r in enumerate(RS)}
    RANKS = list(ranks) if ranks is not None else list(RS)

    def sur_layer(l, a):
        k, r, da = a
        return (float(sens[l, KI[k], RI[r]]) if k else 0.0) + (float(att[l]) if da else 0.0)

    def sur(arch):
        return sum(sur_layer(l, a) for l, a in enumerate(arch))

    OPTS = [[(k, r, da) for k in KG for r in RANKS if not (k == 0 and r) for da in (False, True)] for _ in range(L)]

    # ---- exact multiple-choice knapsack: minimise sum_l score(l, a_l) s.t. cost(a) <= c
    UNIT = 1e-4

    def dp_score(c, score):
        base_c = [min(layer_cost(l, a) for a in OPTS[l]) for l in range(L)]
        B = int((c - sum(base_c)) / UNIT)
        if B < 0:
            raise ValueError(f"budget {c} below the cheapest architecture {sum(base_c):.4f}")
        opts = [[(int(math.ceil((layer_cost(l, a) - base_c[l]) / UNIT - 1e-9)), score(l, a), a) for a in OPTS[l]] for l in range(L)]
        INF = float("inf")
        best = torch.full((B + 1,), INF, dtype=torch.float64)
        best[0] = 0.0
        choice = []
        for l in range(L):
            nb = torch.full((B + 1,), INF, dtype=torch.float64)
            arg = torch.full((B + 1,), -1, dtype=torch.long)
            for i, (cu, v, _) in enumerate(opts[l]):
                if cu > B:
                    continue
                cand = torch.full((B + 1,), INF, dtype=torch.float64)
                cand[cu:] = best[:B + 1 - cu] + v
                m = cand < nb
                nb[m] = cand[m]
                arg[m] = i
            choice.append(arg)
            best = nb
        b = int(torch.argmin(best))
        arch = [None] * L
        for l in reversed(range(L)):
            i = int(choice[l][b])
            cu, _, a = opts[l][i]
            arch[l] = a
            b -= cu
        return arch

    def dp(c):
        return dp_score(c, sur_layer)

    # ---- budget-preserving moves
    def steps(l, a):
        k, r, da = a
        out = []
        j = KI[k]
        if j + 1 < len(KG):
            out.append((KG[j + 1], r, da))
        if j > 0:
            out.append((KG[j - 1], r if KG[j - 1] else 0, da))
        if k and len(RANKS) > 1:
            q = RANKS.index(r)
            if q + 1 < len(RANKS):
                out.append((k, RANKS[q + 1], da))
            if q > 0:
                out.append((k, RANKS[q - 1], da))
        out.append((k, r, not da))
        return out

    def fill(arch, c):
        """greedy: spend leftover budget on the moves with the best surrogate gain per unit cost"""
        arch = list(arch)
        cur = cost_of(arch)
        while True:
            best = None
            for l in range(L):
                for b in steps(l, arch[l]):
                    dc = layer_cost(l, b) - layer_cost(l, arch[l])
                    if dc <= 0 or cur + dc > c:
                        continue
                    gain = (sur_layer(l, arch[l]) - sur_layer(l, b)) / dc
                    if gain > 0 and (best is None or gain > best[0]):
                        best = (gain, l, b, dc)
            if best is None:
                return arch
            _, l, b, dc = best
            arch[l] = b
            cur += dc

    TOL = 0.003

    def propose(arch, c, rng):
        a = list(arch)
        for _ in range(rng.choice([1, 1, 2])):
            i, j = rng.sample(range(L), 2)
            up = [b for b in steps(i, a[i]) if layer_cost(i, b) > layer_cost(i, a[i])]
            dn = [b for b in steps(j, a[j]) if layer_cost(j, b) < layer_cost(j, a[j])]
            if not up or not dn:
                return None
            a[i] = rng.choice(up)
            a[j] = rng.choice(dn)
        if cost_of(a) > c:
            j = rng.randrange(L)
            dn = [b for b in steps(j, a[j]) if layer_cost(j, b) < layer_cost(j, a[j])]
            if not dn:
                return None
            a[j] = rng.choice(dn)
        if cost_of(a) > c:
            return None
        a = fill(a, c)
        if cost_of(a) < c - TOL or a == list(arch):
            return None
        return a

    def local_search(start, c, rng, E=1200, P=200, T=6, X=2, patience=5):
        """surrogate-screened first-improvement search: P proposals ranked by S, T best + X random get the true energy"""
        cur, ecur = list(start), true_kl(start)
        used, stall, hist = 1, 0, [round(ecur, 5)]
        while used < E and stall < patience:
            pool = {}
            for _ in range(P * 5):
                a = propose(cur, c, rng)
                if a is not None:
                    pool[tuple(a)] = sur(a)
                if len(pool) >= P:
                    break
            if not pool:
                break
            ranked = sorted(pool, key=pool.get)
            pick = ranked[:T] + rng.sample(ranked[T:], min(X, max(0, len(ranked) - T)))
            best = None
            for a in pick:
                v = true_kl(list(a))
                used += 1
                if best is None or v < best[0]:
                    best = (v, list(a))
            if best[0] < ecur - 1e-4:
                cur, ecur, stall = best[1], best[0], 0
            else:
                stall += 1
            hist.append(round(ecur, 5))
        return cur, ecur, used, hist

    def mcmc(start, e0, c, rng, steps_n=640, thin=80, tau=0.0025, da=True):
        """Metropolis on p*(a | c) ~ exp(-E / T), T = tau * e0. da=True: two-stage delayed acceptance (stage 1 on the surrogate,
        stage 2 on the true energy with the surrogate ratio divided out), which leaves the same target invariant."""
        Tm = tau * e0
        cur, ecur, acc, samples = list(start), e0, 0, []
        scur = sur(cur)
        for s in range(1, steps_n + 1):
            a = None
            for _ in range(50):
                a = propose(cur, c, rng)
                if a is not None:
                    break
            if a is not None:
                sa = sur(a)
                ok1 = (not da) or sa <= scur or rng.random() < math.exp(-(sa - scur) / Tm)
                if ok1:
                    v = true_kl(a)
                    lr = -(v - ecur) / Tm + ((sa - scur) / Tm if da else 0.0)
                    if lr >= 0 or rng.random() < math.exp(lr):
                        cur, ecur, scur, acc = a, v, sa, acc + 1
            if s % thin == 0:
                samples.append((list(cur), ecur))
        return samples, acc / steps_n

    def ev(arch, tag="", ppl=True, **kw):
        set_arch(arch)
        r = {"tag": tag, "cost": round(cost_of(arch), 4), "sur": round(sur(arch), 5),
             "kl_search": round(kl_on(calsr, lp_s), 5), "kl_heldout": round(kl_on(calho, lp_h), 5),
             "pplfull": round(M.perplexity(model, tall, dev), 3) if ppl else None,
             "attn_dropped": sum(bool(a[2]) for a in arch), "ffn_removed": sum(a[0] == G for a in arch),
             "k_per_layer": [a[0] for a in arch], "r_per_layer": [a[1] for a in arch], "attn_per_layer": [int(a[2]) for a in arch]}
        r.update(kw)
        reset()
        if verbose:
            log(tag, {x: r[x] for x in ("cost", "kl_search", "kl_heldout", "pplfull", "attn_dropped", "ffn_removed")})
        return r

    return types.SimpleNamespace(**{k: v for k, v in locals().items() if not k.startswith("_")})


def arch_to_json(arch):
    return [[int(k), int(r), bool(da)] for k, r, da in arch]


def arch_from_json(a):
    return [(int(k), int(r), bool(da)) for k, r, da in a]
