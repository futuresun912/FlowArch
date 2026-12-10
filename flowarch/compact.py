"""Physically compressed model for a FlowArch architecture (real weights, smaller GEMMs).

FFN with w kept neurons and repair rank r over the n_rem removed neurons, as two fused GEMMs plus the repair core:
    z  = x @ [Wg_keep; Wu_keep; Ag; Au]^T                    (d -> 2w + 2r)
    h  = act(z_g) * z_u
    hb = act(z_rg @ Bg^T) * (z_ru @ Bu^T)                    (r -> n_rem, batched)
    y  = [h, hb @ Ad^T] @ [Wd_keep, Bd]^T                    (w + r -> d)
Dropped attention / FFN: zero output (residual identity). Widths are zero-padded to multiples of `align` (tensor-core tiles; the
function is unchanged). This is the deployed form timed in the paper.
"""
import json
import os

import torch
import torch.nn as nn


def _pad(n, align):
    return 0 if n == 0 else -(-n // align) * align


class CompactFFN(nn.Module):
    def __init__(self, d, w, r, n_rem, act, dtype, dev, align=128):
        super().__init__()
        self.w, self.r, self.n_rem, self.act = _pad(w, align), r, _pad(n_rem, align) if r else 0, act
        z = lambda *s: torch.zeros(*s, device=dev, dtype=dtype)
        self.W1 = nn.Parameter(z(2 * self.w + 2 * r, d), requires_grad=False)
        self.W2 = nn.Parameter(z(d, self.w + r), requires_grad=False)
        if r:
            self.B = nn.Parameter(z(2, self.n_rem, r), requires_grad=False)
            self.Ad = nn.Parameter(z(r, self.n_rem), requires_grad=False)

    def forward(self, x):
        sh = x.shape
        x = x.reshape(-1, sh[-1])
        w, r = self.w, self.r
        zz = x @ self.W1.t()
        h = self.act(zz[:, :w]) * zz[:, w:2 * w]
        if r:
            zr = zz[:, 2 * w:].reshape(-1, 2, r).transpose(0, 1)
            hb = torch.bmm(zr, self.B.transpose(1, 2))
            h = torch.cat([h, (self.act(hb[0]) * hb[1]) @ self.Ad.t()], 1)
        return (h @ self.W2.t()).reshape(sh)


class ZeroFFN(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


class ZeroAttn(nn.Module):
    def forward(self, hidden_states, *a, **kw):
        return torch.zeros_like(hidden_states), None


def layer_specs(S, arch):
    """per layer: (w kept neurons, repair rank, n removed neurons, drop attention)"""
    return [(S.I - S.NR[l][k], r if k else 0, S.NR[l][k], bool(da)) for l, (k, r, da) in enumerate(arch)]


@torch.no_grad()
def _fill(m, S, l, k, r):
    """copy the real weights of layer l (option k, r) into the CompactFFN m"""
    o = S.ORIG_MLP[l]
    keep = (S.GA[l] < S.G - k).nonzero(as_tuple=True)[0]
    w = keep.numel()
    W1, W2 = m.W1, m.W2
    if w:
        W1[:w] = o.gate_proj.weight[keep]
        W1[m.w:m.w + w] = o.up_proj.weight[keep]
        W2[:, :w] = o.down_proj.weight[:, keep]
    if r:
        (Ag, Bg), (Au, Bu), (Ad, Bd) = (S.FAC[l][k][n] for n in ("g", "u", "d"))
        dt = W1.dtype
        W1[2 * m.w:2 * m.w + r] = Ag[:r].to(W1.device, dt)
        W1[2 * m.w + r:2 * m.w + 2 * r] = Au[:r].to(W1.device, dt)
        n = Bg.shape[0]
        m.B[0, :n] = Bg[:, :r].to(W1.device, dt)
        m.B[1, :n] = Bu[:, :r].to(W1.device, dt)
        m.Ad[:, :n] = Ad[:r].to(W1.device, dt)
        W2[:, m.w:m.w + r] = Bd[:, :r].to(W1.device, dt)


def _install(model, specs, align, build=True):
    layers = model.model.layers
    d = model.config.hidden_size
    dt = layers[0].self_attn.o_proj.weight.dtype
    dev = layers[0].self_attn.o_proj.weight.device
    act = layers[0].mlp.act_fn
    out = []
    for l, (w, r, n_rem, da) in enumerate(specs):
        if w == model.config.intermediate_size:
            out.append(None)
        else:
            layers[l].mlp = ZeroFFN() if (w == 0 and r == 0) else CompactFFN(d, w, r, n_rem, act, dt, dev, align)
            out.append(layers[l].mlp)
        if da:
            layers[l].self_attn = ZeroAttn()
    return out


def materialize(S, arch, align=128):
    """Turns S.model into the compressed model for `arch` IN PLACE (the space S can no longer be used afterwards). Returns specs."""
    specs = layer_specs(S, arch)
    mods = _install(S.model, specs, align)
    for l, ((k, r, da), m) in enumerate(zip(arch, mods)):
        if isinstance(m, CompactFFN):
            _fill(m, S, l, k, r if k else 0)
    import gc
    S.ORIG_MLP.clear(); S.ORIG_ATT.clear(); S.FAC.clear()
    gc.collect(); torch.cuda.empty_cache()
    return specs


def block_params(model):
    return sum(p.numel() for n, p in model.named_parameters() if ".layers." in n)


def save(model, specs, path, model_id, tokenizer_id=None, align=128):
    """Saves only the compressed transformer blocks + the layer specs; load() rebuilds the model from the base checkpoint."""
    os.makedirs(path, exist_ok=True)
    state = {k: v.cpu() for k, v in model.state_dict().items() if ".layers." in k}
    torch.save(state, f"{path}/blocks.pt")
    json.dump({"model_id": model_id, "tokenizer_id": tokenizer_id, "align": align, "specs": [list(s) for s in specs]},
              open(f"{path}/flowarch.json", "w"), indent=1)


def load(path, device="cuda", dtype=torch.bfloat16):
    from .model import load_model
    meta = json.load(open(f"{path}/flowarch.json"))
    tok, model = load_model(meta["model_id"], meta.get("tokenizer_id"), device=device, dtype=dtype)
    _install(model, [tuple(s) for s in meta["specs"]], meta["align"])
    missing, unexpected = model.load_state_dict(torch.load(f"{path}/blocks.pt"), strict=False)
    assert not unexpected and not any(".layers." in k for k in missing), (unexpected, [k for k in missing if ".layers." in k][:5])
    return tok, model
