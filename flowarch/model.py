"""Backbone loading, WikiText-2 data, perplexity and the FFN neuron grouping.

All calibration statistics (grouping, repair factors, sensitivities, search energy) use WikiText-2 TRAIN sequences; perplexity uses the
full WikiText-2 TEST set in 512-token chunks.
"""
import math
import random

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

_ENC = {}


def load_model(model_id, tokenizer_id=None, device="cuda", dtype=torch.bfloat16):
    """Frozen HF causal LM (Llama / Mistral / Qwen2 layout: model.model.layers[i].{self_attn, mlp})."""
    tok = AutoTokenizer.from_pretrained(tokenizer_id or model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def _wikitext(split):
    """WikiText-2 (raw); canonical hub id first, the legacy un-namespaced id as a fallback (older caches)."""
    try:
        return load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    except Exception:
        return load_dataset("wikitext", "wikitext-2-raw-v1", split=split)


def wikitext_ids(tok, split):
    key = (tok.name_or_path, split)
    if key not in _ENC:
        text = "\n\n".join(_wikitext(split)["text"])
        _ENC[key] = tok(text, return_tensors="pt").input_ids[0]
    return _ENC[key]


def test_chunks(tok, seqlen=512):
    """Full WikiText-2 test set as consecutive non-overlapping chunks."""
    enc = wikitext_ids(tok, "test")
    return [enc[i * seqlen:(i + 1) * seqlen].unsqueeze(0) for i in range(len(enc) // seqlen)]


def calib_seqs(tok, device, n=32, seqlen=512, seed=42):
    """n random windows of WikiText-2 TRAIN (seeded)."""
    enc = wikitext_ids(tok, "train")
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        s = rng.randint(0, max(len(enc) - seqlen - 1, 0))
        out.append(enc[s:s + seqlen].unsqueeze(0).to(device))
    return out


def logits(model, ids):
    return model(input_ids=ids, use_cache=False).logits.float()


@torch.no_grad()
def perplexity(model, chunks, device="cuda"):
    nll, ntok = 0.0, 0
    for ids in chunks:
        ids = ids.to(device)
        lg = logits(model, ids)[:, :-1]
        lab = ids[:, 1:]
        nll += F.cross_entropy(lg.reshape(-1, lg.size(-1)), lab.reshape(-1), reduction="sum").item()
        ntok += lab.numel()
    return math.exp(nll / ntok)


@torch.no_grad()
def ffn_grouping(model, calib, G):
    """Importance-ordered FFN groups. Neuron importance = ||W_down[:, i]|| * sqrt(E[h_i^2]) (Wanda-style); neurons are sorted by
    importance and cut into G equal groups, group 0 = most important. Returns assign (L, I): neuron -> group id."""
    layers = model.model.layers
    L, I = len(layers), model.config.intermediate_size
    dev = layers[0].mlp.down_proj.weight.device
    gs = I // G
    sq = [torch.zeros(I, device=dev) for _ in range(L)]
    nt = [0] * L

    def mk(l):
        def pre(m, a):
            x = a[0].detach().reshape(-1, I).float()
            sq[l] += x.pow(2).sum(0)
            nt[l] += x.shape[0]
        return pre

    hs = [ly.mlp.down_proj.register_forward_pre_hook(mk(l)) for l, ly in enumerate(layers)]
    for ids in calib:
        logits(model, ids.to(dev))
    for h in hs:
        h.remove()
    assign = torch.zeros(L, I, dtype=torch.long, device=dev)
    for l, ly in enumerate(layers):
        imp = ly.mlp.down_proj.weight.float().norm(dim=0) * (sq[l] / max(nt[l], 1)).sqrt()
        order = torch.argsort(imp, descending=True)
        assign[l, order] = torch.arange(I, device=dev) // gs
    return assign


def block_param_weights(cfg):
    """Dense parameter counts of one attention block (q, k, v, o) and one FFN block (gate, up, down)."""
    H = cfg.num_attention_heads
    Hkv = getattr(cfg, "num_key_value_heads", H)
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    d, I = cfg.hidden_size, cfg.intermediate_size
    w_attn = d * H * hd + 2 * d * Hkv * hd + H * hd * d
    w_ffn = 3 * d * I
    return float(w_attn), float(w_ffn)
