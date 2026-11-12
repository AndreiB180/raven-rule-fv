"""Shared helpers for the phase-2 GPU scripts (fvlib from 02_rpm_rule_fv, unchanged)."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "02_rpm_rule_fv"))
import rpm_attr as A  # noqa: E402
from fvlib import FV  # noqa: E402,F401


def shape_ids(fv):
    ids = []
    for w in A.SHAPES:
        x = fv.tok(" " + w, add_special_tokens=False).input_ids
        assert len(x) == 1, f"' {w}' is not one token for this tokenizer"
        ids.append(x[0])
    return ids


def cand_ids(fv):
    """Answer candidates saved per item: the ten digits, then the shape words (same order as A.SHAPES)."""
    return list(fv.digit_ids) + shape_ids(fv)


def answer_id(fv, it, sids=None):
    if it["attr"] == "shape":
        return (sids or shape_ids(fv))[it["answer"]]
    return fv.digit_ids[it["answer"]]


def answer_col(it):
    """Index of the answer in cand_ids()."""
    return 10 + it["answer"] if it["attr"] == "shape" else it["answer"]


@torch.no_grad()
def top1_batch(fv, prompts, bs=16):
    """Top-1 next token for many different prompts, left-padded batches; position ids follow the mask, so every prompt
    sees the same positions as when run alone. No intervention (hooks idle)."""
    assert fv.add_vec is None and fv.mode is None
    out = []
    pad = fv.tok.pad_token_id if fv.tok.pad_token_id is not None else 0
    for i in range(0, len(prompts), bs):
        ids = [fv.ids(p)[0] for p in prompts[i:i + bs]]
        T = max(len(x) for x in ids)
        X = torch.full((len(ids), T), pad, dtype=torch.long, device=fv.dev)
        M = torch.zeros((len(ids), T), dtype=torch.long, device=fv.dev)
        for j, x in enumerate(ids):
            X[j, T - len(x):] = x
            M[j, T - len(x):] = 1
        pos = (M.cumsum(-1) - 1).clamp(min=0)
        lg = fv.model(input_ids=X, attention_mask=M, position_ids=pos).logits[:, -1].float()
        out += lg.argmax(-1).tolist()
    return out


# ---------------- interventions at the last token: compute the prefix once ----------------
# Every intervention here (adding a vector to a layer's output, replacing a head's output) acts on the LAST token only.
# In a causal model nothing before it changes, so the keys / values of the first T-1 tokens are computed once and each
# condition only reruns the last token (batch = number of conditions). Same numbers as rerunning the whole prompt up
# to bf16 noise; attr_fv.py checks this against fvlib's full-prompt versions at start-up.
from transformers import DynamicCache  # noqa: E402


class Prefix:
    def __init__(self, fv, prompt):
        x = fv.ids(prompt)
        self.last = x[:, -1:]
        with torch.no_grad():
            self.kv = fv.model(input_ids=x[:, :-1], use_cache=True).past_key_values.to_legacy_cache()

    def cache(self, n):
        return DynamicCache.from_legacy_cache(tuple((k.expand(n, *k.shape[1:]).contiguous(), v.expand(n, *v.shape[1:]).contiguous())
                                                    for k, v in self.kv))

    @torch.no_grad()
    def logits(self, fv, n):
        return fv.model(input_ids=self.last.repeat(n, 1), past_key_values=self.cache(n), use_cache=True).logits[:, -1].float()


@torch.no_grad()
def logprobs_vecs(fv, prompt, vecs, layers, cands, chunk=48, prefix=None):
    """For one prompt and a list of (vector or None, layer): log P over the full vocabulary restricted to `cands`,
    and the top-1 token id, per condition. Vectors are added at the last token after decoder layer `layer`."""
    P = prefix or Prefix(fv, prompt)
    lps, tops = [], []
    for i in range(0, len(vecs), chunk):
        vl, ll = vecs[i:i + chunk], layers[i:i + chunk]
        fv.add_vec = torch.stack([torch.zeros(fv.hidden, device=fv.dev) if v is None else v.to(fv.dev) for v in vl])
        fv.add_which = [-1 if v is None else l for v, l in zip(vl, ll)]
        try:
            lg = P.logits(fv, len(vl))
        finally:
            fv.add_vec = None
        lps.append(torch.log_softmax(lg, -1)[:, cands].cpu())
        tops += lg.argmax(-1).tolist()
    return torch.cat(lps).numpy(), tops


@torch.no_grad()
def logprobs_vecs_slow(fv, prompt, vecs, layers, cands, chunk=24):
    """Reference: the same, rerunning the whole prompt (fvlib.logits) for every condition."""
    lps, tops = [], []
    for i in range(0, len(vecs), chunk):
        vl, ll = vecs[i:i + chunk], layers[i:i + chunk]
        fv.add_vec = torch.stack([torch.zeros(fv.hidden, device=fv.dev) if v is None else v.to(fv.dev) for v in vl])
        fv.add_which = [-1 if v is None else l for v, l in zip(vl, ll)]
        try:
            lg = fv.logits(prompt, batch=len(vl))
        finally:
            fv.add_vec = None
        lps.append(torch.log_softmax(lg, -1)[:, cands].cpu())
        tops += lg.argmax(-1).tolist()
    return torch.cat(lps).numpy(), tops


@torch.no_grad()
def layer_sweep(fv, prompts_tids, vec, chunk=40):
    """Accuracy of top-1 == target with vec added at each layer (index l) and without (returned separately)."""
    import numpy as np
    L = fv.L
    hits = np.zeros(L)
    base = 0
    for prompt, tid in prompts_tids:
        P = Prefix(fv, prompt)
        tops = []
        conds = [-1] + list(range(L))
        for i in range(0, len(conds), chunk):
            w = conds[i:i + chunk]
            fv.add_vec, fv.add_which = vec, w
            try:
                tops += P.logits(fv, len(w)).argmax(-1).tolist()
            finally:
                fv.add_vec = None
        base += tops[0] == tid
        hits += np.array(tops[1:]) == tid
    n = max(len(prompts_tids), 1)
    return hits / n, base / n


@torch.no_grad()
def cie_fast(fv, prompts, targets, means):
    """fvlib.FV.cie (exact per-head CIE: P(target) after replacing head (l, h)'s last-token output with its mean, minus
    the clean P), computed with the prefix cache."""
    out = torch.zeros(len(prompts), fv.L, fv.H)
    for t, (p, tid) in enumerate(zip(prompts, targets)):
        P = Prefix(fv, p)
        p0 = torch.softmax(P.logits(fv, 1)[0], -1)[tid].item()
        fv.mode, fv.patch_heads = "patch", list(range(fv.H))
        try:
            for l in range(fv.L):
                fv.patch_layer = l
                fv.patch_vals = [means[l, h].to(fv.dev, torch.bfloat16) for h in range(fv.H)]
                pr = torch.softmax(P.logits(fv, fv.H), -1)[:, tid]
                out[t, l] = (pr - p0).cpu()
        finally:
            fv.mode = None
    return out


@torch.no_grad()
def cie_whole_layers(fv, prompt, tid, means, layers):
    """Reference for the self-check: fvlib.FV.cie's whole-prompt computation, restricted to some layers
    (rows of the other layers are zero)."""
    out = torch.zeros(fv.L, fv.H)
    x = fv.ids(prompt)
    p0 = torch.softmax(fv.model(input_ids=x).logits[0, -1].float(), -1)[tid].item()
    fv.mode, fv.patch_heads = "patch", list(range(fv.H))
    try:
        for l in layers:
            fv.patch_layer = l
            fv.patch_vals = [means[l, h].to(fv.dev, torch.bfloat16) for h in range(fv.H)]
            pr = torch.softmax(fv.model(input_ids=x.repeat(fv.H, 1)).logits[:, -1].float(), -1)[:, tid]
            out[l] = (pr - p0).cpu()
    finally:
        fv.mode = None
    return out
