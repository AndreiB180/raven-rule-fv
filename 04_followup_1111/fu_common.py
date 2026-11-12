"""Shared helpers for the 11/11 follow-up experiments (E-A ... E-F). Imports fvlib / rpm_gen from ../02_rpm_rule_fv
without modifying them. Nothing here changes the behaviour of the 02 / 03 scripts.
"""
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "02_rpm_rule_fv"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import rpm_gen as G  # noqa: E402
from fvlib import FV  # noqa: E402

K = 2
DS = [-2, -1, 1, 2]
ALL = G.RULES + ["copy"]
key = lambda m: tuple(map(tuple, m))  # noqa: E731


class Log:
    def __init__(self, out):
        self.out, self.t0 = out, time.time()
        os.makedirs(out, exist_ok=True)

    def __call__(self, m):
        line = f"[{time.time() - self.t0:7.1f}s] {m}"
        print(line, flush=True)
        open(os.path.join(self.out, "log.txt"), "a").write(line + "\n")


# ---------- original data, rebuilt exactly as in stats_eval.py (no model involved) ----------
def rebuild_v1(seed=0, n=(("train", 200), ("valid", 120), ("test", 200))):
    """rule_fv.py seed 0: per rule (query matrices used in train/valid, matrices used as shots in train/valid)."""
    rng = random.Random(seed)
    new_item = lambda r: G.gen_copy_item(rng) if r == "copy" else G.gen_item(r, rng)  # noqa: E731
    shot = lambda r: G.gen_copy_item(rng)["matrix"] if r == "copy" else G.gen_matrix(r, rng)  # noqa: E731
    pool = {r: [shot(r) for _ in range(300)] for r in ALL}
    used = {}
    for r in ALL:
        q, s = set(), set()
        for split, m in n:
            for _ in range(m):
                it = new_item(r)
                shots = rng.sample(pool[r], K)
                [G.build_prompt(it, shots, v, rng) for v in ("full", "corrupted", "zero")]
                if split != "test":
                    q.add(key(it["matrix"]))
                    s.update(key(x) for x in shots)
        used[r] = (q, s)
    return used


def prog_matrix(d, rng):
    while True:
        m = G.gen_matrix("progression", rng)
        if m[0][1] - m[0][0] == d:
            return m


def rebuild_v2(seed=1, n_tr=120, n_va=80, n_te=120):
    """prog_succ.py seed 1: per d (query matrices used in train/valid, matrices used as shots)."""
    rng = random.Random(seed)

    def prog_item(d):
        while True:
            it = G.make_item("progression", prog_matrix(d, rng))
            if it is not None:
                return it

    used = {}
    for d in DS:
        q, s = set(), set()
        for split, m in (("train", n_tr), ("valid", n_va), ("test", n_te)):
            for _ in range(m):
                it = prog_item(d)
                shots = [prog_matrix(d, rng) for _ in range(K)]
                [G.build_prompt(dict(it, d=d), shots, v, rng) for v in ("full", "corrupted", "zero")]
                if split != "test":
                    q.add(key(it["matrix"]))
                    s.update(key(x) for x in shots)
        used[d] = (q, s)
    return used


def heldout_items(make, excl, n, tries=40000):
    """Up to n items with distinct query matrices, none in excl."""
    out, seen = [], set()
    for _ in range(tries):
        if len(out) >= n:
            break
        it = make()
        if it is None:
            continue
        k_ = key(it["matrix"])
        if k_ in excl or k_ in seen:
            continue
        seen.add(k_)
        out.append(it)
    return out


def shots_for(it, shot_m, k=K):
    shots = []
    while len(shots) < k:
        m = shot_m()
        if key(m) != key(it["matrix"]):
            shots.append(m)
    return shots


def mstr(m):
    return "|".join("".join(map(str, r_)) for r_ in m)


# ---------- batched multi-layer head replacement at the last token ----------
class BatchSwap:
    """plan = {layer: (batch_idx[n], head_idx[n], values[n, D])}; row b of the batch gets head h of that layer
    replaced by the value at the last token (input of o_proj, same place as fvlib's patch / transplant2's swap)."""

    def __init__(self, fv):
        self.fv, self.plan = fv, None
        for l in range(fv.L):
            fv.layers[l].self_attn.o_proj.register_forward_pre_hook(self._hook(l))

    def _hook(self, l):
        def fn(module, inp):
            if self.plan is None or l not in self.plan:
                return
            b, h, v = self.plan[l]
            x = inp[0].clone()
            B, T, _ = x.shape
            x.view(B, T, self.fv.H, self.fv.D)[b.to(x.device), -1, h.to(x.device)] = v.to(x.device, x.dtype)
            return (x,)
        return fn

    @staticmethod
    def compile(conds):
        """conds: one entry per batch row, each a list of (layer, head, tensor[D])."""
        by = {}
        for bi, c in enumerate(conds):
            for l, h, v in c:
                e = by.setdefault(int(l), ([], [], []))
                e[0].append(bi), e[1].append(int(h)), e[2].append(v)
        return {l: (torch.tensor(b), torch.tensor(h), torch.stack(v)) for l, (b, h, v) in by.items()}


@torch.no_grad()
def digit_lp(fv, prompt, n=1, vl=None, ll=None, swap=None, plan=None):
    """log P(digit 0..9) over the whole vocabulary and 'top-1 is a digit', for a batch of n interventions:
    additive vectors (vl, ll as in stats_eval.digit_logprobs) and / or a BatchSwap plan."""
    if vl is not None:
        fv.add_vec = torch.stack([torch.zeros(fv.hidden, device=fv.dev) if v is None else v.to(fv.dev) for v in vl])
        fv.add_which = [-1 if v is None else l for v, l in zip(vl, ll)]
    if swap is not None:
        swap.plan = plan
    try:
        lg = fv.logits(prompt, batch=n)
    finally:
        fv.add_vec = None
        if swap is not None:
            swap.plan = None
    lp = torch.log_softmax(lg, -1)
    dig = torch.tensor(fv.digit_ids, device=lp.device)
    return lp[:, dig].cpu().numpy(), torch.isin(lg.argmax(-1), dig).cpu().numpy(), lg.argmax(-1).cpu().tolist()


def lp_cols(lp):
    return {f"lp{d}": float(lp[d]) for d in range(10)}


def extract_task(fv, train, valid, log, name, n_mean=100, n_cie=50, k=10):
    """rule_fv.py steps 1-3 for one task. Items need 'full', 'corrupted', 'tid'. Returns means, cie, heads, vec, layer, sweep."""
    for it in train + valid:
        it["ok_full"] = fv.logits(it["full"]).argmax(-1).item() == it["tid"]
    tr = [i for i in train if i["ok_full"]][:n_mean]
    va = [i for i in valid if i["ok_full"] and i["corrupted"] is not None]
    means = fv.head_means([i["full"] for i in tr])
    cie = fv.cie([i["corrupted"] for i in va[:n_cie]], [i["tid"] for i in va[:n_cie]], means)
    heads = fv.top_heads(cie.mean(0), k)
    vec = fv.build(means, heads)
    res = np.array([fv.predict_layers(i["corrupted"], vec) for i in va])
    hit = res == np.array([i["tid"] for i in va])[:, None]
    layer = int(hit[:, 1:].mean(0).argmax())
    log(f"extract {name}: train ok {np.mean([i['ok_full'] for i in train]):.3f}, n_mean={len(tr)} n_cie={min(len(va), n_cie)}; "
        f"valid corrupted {hit[:, 0].mean():.3f} -> {hit[:, 1:].mean(0).max():.3f} @ layer {layer}")
    sweep = [{"task": name, "layer": l, "valid_acc": float(hit[:, 1 + l].mean()), "base": float(hit[:, 0].mean())} for l in range(fv.L)]
    return {"means": means, "cie": cie, "heads": heads, "vec": vec, "layer": layer, "sweep": sweep,
            "valid_full_acc": float(np.mean([i["ok_full"] for i in valid]))}
