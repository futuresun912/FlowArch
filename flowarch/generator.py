"""Budget-conditional nested MeanFlow generator, budget-exact projection and the energy verifier.

Descriptor (per layer, 3 levels, level-major): attention keep (+-1), FFN keep fraction (mapped to [-1, 1]), log2(1 + r) / log2(1 + RMAX)
(mapped to [-1, 1]). Level i is a MeanFlow (average-velocity) network conditioned on the Fourier-embedded budget and on levels < i.
  train      nested MeanFlow objective (logit-normal (t, r), 25% r != t), adaptive loss weighting, budget-smoothness prior (Eq. 14)
             in the second half of training; data = every architecture the teachers scored, with SNIS (Gibbs) weights per anchor.
  sample     3 average-velocity jumps per level; candidate 0 is the z = 0 draw.
  project    budget-exact projection: exact DP on squared descriptor distance, then surrogate fill.
  Verifier   MLP ensemble predicting log E from (descriptor, budget, log surrogate).
"""
import copy
import math
import time

import torch
import torch.nn as nn


class Descriptor:
    def __init__(self, S):
        self.S, self.L, self.NF = S, S.L, 3
        self.RMAXL = math.log2(1 + max(S.RS))

    def phi(self, a):
        k, r, da = a
        return [-1.0 if da else 1.0, 2 * (1 - k / self.S.G) - 1, 2 * math.log2(1 + r) / self.RMAXL - 1]

    def Phi(self, arch):
        return torch.tensor([self.phi(a) for a in arch]).t().reshape(-1)

    def project(self, x, c):
        x = x.view(self.NF, self.L).t().tolist()
        a = self.S.dp_score(c, lambda l, o: sum((p - q) ** 2 for p, q in zip(self.phi(o), x[l])))
        return self.S.fill(a, c)


def fourier(c, n=8):
    f = (2 ** torch.arange(n, device=c.device).float()) * math.pi
    z = (c.view(-1, 1) - 0.775) / 0.175 * f
    return torch.cat([torch.sin(z), torch.cos(z), c.view(-1, 1)], 1)


class Level(nn.Module):
    def __init__(self, L, din_cond, hid=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(L + 2 * 16 + din_cond, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(),
                                 nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, L))

    def forward(self, z, r, t, cond):
        return self.net(torch.cat([z, fourier(t, 8)[:, :16], fourier(r, 8)[:, :16], cond], 1))


class Generator(nn.Module):
    def __init__(self, L, NF=3):
        super().__init__()
        self.L, self.NF = L, NF
        self.levels = nn.ModuleList([Level(L, 17 + i * L) for i in range(NF)])

    def cond(self, c, prev):
        return torch.cat([fourier(c)] + prev, 1)

    def sample(self, c, z0s, steps=3):
        prev = []
        for i, lev in enumerate(self.levels):
            cond = self.cond(c, prev)
            z = z0s[i]
            for s in range(steps):
                t = torch.full_like(c, 1 - s / steps)
                r = torch.full_like(c, 1 - (s + 1) / steps)
                z = z - (t - r).view(-1, 1) * lev(z, r, t, cond)
            prev.append(z)
        return torch.cat(prev, 1)


def snis_weights(E, trel=0.01):
    E = torch.tensor(E, dtype=torch.float64)
    w = torch.exp(-(E - E.min()) / (trel * E.min()))
    return (w / w.sum()).tolist()


def dataset(D, T, trel=0.01):
    """(X, C, W): descriptors, budgets and SNIS weights of every teacher-scored architecture (weights sum to 1 per anchor)."""
    X, C, W = [], [], []
    for t in T.values():
        w = snis_weights([e for _, e in t["visited"]], trel)
        for (a, _), wi in zip(t["visited"], w):
            X.append(D.Phi([tuple(z) for z in a]))
            C.append(t["budget"])
            W.append(wi)
    W = torch.tensor(W)
    return torch.stack(X).float(), torch.tensor(C).float(), W / W.sum() * len(T)


def train(D, X, C, W, dev, iters=16000, bs=256, seed=0, eq14_w=0.02, p_neq=0.25):
    L, NF = D.L, D.NF
    torch.manual_seed(seed)
    X, C, W = X.to(dev), C.to(dev), W.to(dev)
    g = Generator(L, NF).to(dev)
    opt = torch.optim.AdamW(g.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    t0 = time.time()
    with torch.enable_grad():
        for it in range(iters):
            idx = torch.multinomial(W, bs, replacement=True)
            x = X[idx] + 0.05 * torch.randn(bs, NF * L, device=dev)
            c = C[idx]
            loss = 0.0
            for i, lev in enumerate(g.levels):
                xi = x[:, i * L:(i + 1) * L]
                cond = g.cond(c, [x[:, j * L:(j + 1) * L] for j in range(i)])
                eps = torch.randn_like(xi)
                a_, b_ = torch.sigmoid(torch.randn(bs, device=dev) - 0.4), torch.sigmoid(torch.randn(bs, device=dev) - 0.4)
                t, r = torch.maximum(a_, b_), torch.minimum(a_, b_)
                r = torch.where(torch.rand(bs, device=dev) < p_neq, r, t)
                zt = (1 - t.view(-1, 1)) * xi + t.view(-1, 1) * eps
                v = eps - xi
                u, dudt = torch.func.jvp(lambda z_, r_, t_: lev(z_, r_, t_, cond), (zt, r, t),
                                         (v, torch.zeros_like(r), torch.ones_like(t)))
                err = ((u - (v - (t - r).view(-1, 1) * dudt).detach()) ** 2).mean(1)
                loss = loss + (err / (err.detach() + 1e-3)).mean()
            if eq14_w > 0 and it >= iters // 2:                      # Eq. 14: nearby budgets, same noise -> nearby descriptors
                cb = 0.55 + 0.40 * torch.rand(64, device=dev)
                dc = 0.03 * (2 * torch.rand(64, device=dev) - 1)
                zs = [torch.randn(64, L, device=dev) for _ in range(NF)]
                xa = g.sample(cb, zs, steps=1)
                xb = g.sample((cb + dc).clamp(0.55, 0.95), zs, steps=1)
                loss = loss + eq14_w * (((xa - xb) ** 2).mean(1) / (dc.abs() / 0.05 + 1e-3) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(g.parameters(), 1.0)
            opt.step()
            sched.step()
    g.eval()
    return g, round(time.time() - t0, 1)


def sample(D, g, c, n, seed=0, steps=3):
    """n budget-exact architectures at budget c."""
    dev = next(g.parameters()).device
    gg = torch.Generator(device=dev).manual_seed(seed)
    zs = [torch.randn(n, D.L, device=dev, generator=gg) for _ in range(D.NF)]
    for z in zs:
        z[0].zero_()
    with torch.no_grad():
        x = g.sample(torch.full((n,), c, device=dev), zs, steps=steps)
    return [D.project(x[i].cpu(), c) for i in range(n)]


class Verifier:
    """Ensemble of n MLPs predicting log E(a) from (Phi(a), c, log S(a))."""
    def __init__(self, S, D, T=None, n=5, steps=3000, state=None):
        self.S, self.D = S, D
        if state is not None:
            self.mu, self.sd = state["mu"].to(S.dev), state["sd"].to(S.dev)
            self.nets = []
            for sd_ in state["nets"]:
                net = self._net(len(self.mu))
                net.load_state_dict(sd_)
                net.eval()
                self.nets.append(net)
            return
        VX = torch.stack([self.feats(a, t["budget"]) for t in T.values() for a, _ in t["visited"]]).to(S.dev)
        VY = torch.tensor([math.log(e) for t in T.values() for _, e in t["visited"]], device=S.dev)
        self.mu, self.sd = VX.mean(0), VX.std(0) + 1e-6
        X = (VX - self.mu) / self.sd
        self.nets = []
        for seed in range(n):
            torch.manual_seed(seed)
            net = self._net(VX.shape[1])
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
            with torch.enable_grad():
                for _ in range(steps):
                    i = torch.randint(0, len(X), (512,), device=S.dev)
                    loss = ((net(X[i]).squeeze(1) - VY[i]) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            net.eval()
            self.nets.append(net)

    def _net(self, din):
        return nn.Sequential(nn.Linear(din, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 1)).to(self.S.dev)

    def feats(self, a, c):
        return torch.cat([self.D.Phi([tuple(z) for z in a]).float(), torch.tensor([c, math.log(max(self.S.sur(a), 1e-6))])])

    def __call__(self, archs, c):
        if not archs:
            return []
        X = (torch.stack([self.feats(a, c) for a in archs]).to(self.S.dev) - self.mu) / self.sd
        with torch.no_grad():
            return torch.stack([m(X).squeeze(1) for m in self.nets]).mean(0).tolist()

    def state(self):
        return {"mu": self.mu.cpu(), "sd": self.sd.cpu(), "nets": [copy.deepcopy(m).cpu().state_dict() for m in self.nets]}
