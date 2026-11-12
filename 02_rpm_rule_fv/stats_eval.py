"""Held-out, per-item re-evaluation of the frozen vectors, for statistics (10/26).

The original runs (rule_fv.py seed 0, prog_succ.py seed 1) drew train / valid / test items independently
from small finite spaces, so 28-57% of the const / prog / dist3 test query matrices also occurred in
train or valid (found by M. Da's audit; recomputed with the generator itself). Here the vectors, heads
and injection layers stay exactly as extracted; only the evaluation is redone:
  - the original data are rebuilt (same seeds, no model needed) and every query matrix used for
    extraction or selection (train / valid) is excluded from the new test set; items whose matrix
    appeared anywhere in an extraction prompt (as a shot) are flagged, for a stricter subset;
  - shots of a test prompt never contain the test matrix itself;
  - for every item and condition the log-probabilities of the ten digit tokens are saved, so accuracy,
    logit differences and paired tests can all be computed afterwards (stats_analysis.py).
Conditions: v1 recovery (corrupted context, every vector as in rule_fv.py, plus copy as a target) and
v2 cross-injection (prog:d / plus:k targets, alpha 1 and 3).
usage: python stats_eval.py --model <path> --v1 <rule_fv dir> --v2 <prog_succ dir> --out <dir>

11/09 --headsel_state <fv_state.pt from exact_cie_check.py> adds, to every v1 target, the vectors of one rule built
from the top-k heads of (a) the v1 run's own CIE map and (b) the exact CIE map in that file, k in --headsel_ks.
Head means and the layer choice follow rule_fv.py: the layer is picked on the rule's own valid corrupted prompts
(excluded from the held-out test). Condition names fvk:<rule>:<atp|exact><k>; the v1-CIE, k = k_main vector must
reproduce the saved vector and layer (self-check). --only v1 skips the v2 part.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch

import rpm_gen as G
from fvlib import FV

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--v1", required=True)
p.add_argument("--v2", required=True)
p.add_argument("--out", required=True)
p.add_argument("--antonym_fv", default="")
p.add_argument("--n_rule", type=int, default=200)
p.add_argument("--n_prog", type=int, default=120)
p.add_argument("--seed", type=int, default=1000)
p.add_argument("--only", default="v1,v2")
p.add_argument("--headsel_state", default="")
p.add_argument("--headsel_rule", default="constant")
p.add_argument("--headsel_ks", default="10,80")
args = p.parse_args()
PARTS = args.only.split(",")
os.makedirs(args.out, exist_ok=True)
t0 = time.time()
K = 2
DS = [-2, -1, 1, 2]
ALL = G.RULES + ["copy"]
key = lambda m: tuple(map(tuple, m))


def log(m):
    line = f"[{time.time() - t0:7.1f}s] {m}"
    print(line, flush=True)
    open(os.path.join(args.out, "log.txt"), "a").write(line + "\n")


# ---------- rebuild the original data (no model involved in generation) ----------
def rebuild_v1(seed=0, n=(("train", 200), ("valid", 120), ("test", 200))):
    rng = random.Random(seed)
    new_item = lambda r: G.gen_copy_item(rng) if r == "copy" else G.gen_item(r, rng)
    shot = lambda r: G.gen_copy_item(rng)["matrix"] if r == "copy" else G.gen_matrix(r, rng)
    pool = {r: [shot(r) for _ in range(300)] for r in ALL}
    used, first, valid = {}, {}, {}
    for r in ALL:
        q, s = set(), set()
        valid[r] = []
        for split, m in n:
            for i in range(m):
                it = new_item(r)
                shots = rng.sample(pool[r], K)
                pr = [G.build_prompt(it, shots, v, rng) for v in ("full", "corrupted", "zero")]
                if split == "test" and i == 0:
                    first[r] = pr
                if split == "valid":
                    valid[r].append((it["answer"], pr[0], pr[1]))
                if split != "test":
                    q.add(key(it["matrix"]))
                    s.update(key(x) for x in shots)
        used[r] = (q, s)
    return used, first, valid


def rebuild_v2(seed=1, n_tr=120, n_va=80, n_te=120):
    rng = random.Random(seed)

    def prog_matrix(d):
        while True:
            m = G.gen_matrix("progression", rng)
            if m[0][1] - m[0][0] == d:
                return m

    def prog_item(d):
        while True:
            it = G.make_item("progression", prog_matrix(d))
            if it is not None:
                return it

    used, first = {}, {}
    for d in DS:
        q, s = set(), set()
        for split, m in (("train", n_tr), ("valid", n_va), ("test", n_te)):
            for i in range(m):
                it = prog_item(d)
                shots = [prog_matrix(d) for _ in range(K)]
                pr = [G.build_prompt(dict(it, d=d), shots, v, rng) for v in ("full", "corrupted", "zero")]
                if split == "test" and i == 0:
                    first[f"prog:{d:+d}"] = pr
                if split != "test":
                    q.add(key(it["matrix"]))
                    s.update(key(x) for x in shots)
        used[d] = (q, s)
    return used, first


(used1, first1, valid1), (used2, first2) = rebuild_v1(), rebuild_v2()
# self-check: the rebuilt first test item must equal the example that rule_fv.py / prog_succ.py saved
for run, first in ((args.v1, first1), (args.v2, first2)):
    ex = json.load(open(os.path.join(run, "config.json")))["example"]
    bad = [t for t, pr in first.items() if pr != [ex[t]["full"], ex[t]["corrupted"], ex[t]["zero"]]]
    if bad:
        raise SystemExit(f"rebuilt data differ from {run}/config.json for {bad}: seeds or generator changed")
log("rebuilt train/valid data match the saved examples of both runs")

# ---------- model and frozen vectors ----------
fv = FV(args.model)
L, H = fv.L, fv.H
s1 = torch.load(os.path.join(args.v1, "fv_state.pt"))
S1 = json.load(open(os.path.join(args.v1, "summary.json")))
s2 = torch.load(os.path.join(args.v2, "vecs.pt"))
means, vecs, bl = s1["means"], {r: v.to(fv.dev) for r, v in s1["vecs"].items()}, s1["best_layer"]
rules_x = [r for r in G.RULES if r in S1["extracted"]]
shared_cie = torch.stack([s1["cies"][r].mean(0) for r in rules_x]).mean(0)
shared_heads = fv.top_heads(shared_cie, 10)
vecs_shared = {r: fv.build(means[r], shared_heads) for r in rules_x}
ctrl = {"mean_of_rules": torch.stack([vecs[r] for r in rules_x]).mean(0)}
if "copy" in vecs:
    ctrl["copy"] = vecs["copy"]
if args.antonym_fv and os.path.exists(args.antonym_fv):
    ctrl["antonym"] = torch.load(args.antonym_fv).to(fv.dev)
g = torch.Generator().manual_seed(0)                    # same draws as rule_fv.py
rand_heads = {}
for r in rules_x:
    rand_heads[r] = [[(i // H, i % H) for i in torch.randperm(L * H, generator=g)[:10].tolist()] for _ in range(3)]
v2, bl2 = {k: v.to(fv.dev) for k, v in s2["vecs"].items()}, s2["best_layer"]

# ---------- 11/09: one rule's vector rebuilt from the top-k heads of the v1 CIE map and of an exact CIE map ----------
xv, xmeta = {}, []
if args.headsel_state:
    r = args.headsel_rule
    cfg1 = json.load(open(os.path.join(args.v1, "config.json")))["args"]
    lab = cfg1.get("cie", "exact")
    if lab == "exact":
        raise SystemExit("the v1 run already ranks heads by exact CIE; --headsel_state compares AtP with exact")
    exact = torch.load(args.headsel_state)["cies"][r]
    va = []
    for a, full, cor in valid1[r]:                       # rule_fv.py: valid items solved in full context, corrupted exists
        t = fv.answer_token(a)
        if cor is not None and fv.logits(full).argmax(-1).item() == t:
            va.append((cor, t))
    tids = np.array([t for _, t in va])[:, None]
    for src, cie in ((lab, s1["cies"][r]), ("exact", exact)):
        cm = cie.mean(0)
        for k in [int(x) for x in args.headsel_ks.split(",")]:
            hk = fv.top_heads(cm, k)
            v = fv.build(means[r], hk)
            hit = np.array([fv.predict_layers(c, v) for c, _ in va]) == tids
            lay = int(hit[:, 1:].mean(0).argmax())
            nm = f"fvk:{r}:{src}{k}"
            xv[nm] = (v, lay)
            xmeta.append({"name": nm, "k": k, "layer": lay, "valid_n": len(va), "valid_none": float(hit[:, 0].mean()),
                          "valid_best": float(hit[:, 1:].mean(0).max()), "heads": [list(map(int, h)) for h in hk]})
            log(f"{nm}: {len(va)} valid corrupted prompts, none {hit[:, 0].mean():.3f} -> {hit[:, 1:].mean(0).max():.3f} @ layer {lay}")
            if src == lab and k == cfg1["k_main"]:
                same_v = torch.equal(v, vecs[r]) or torch.allclose(v, vecs[r], rtol=1e-5, atol=1e-4)
                if not (same_v and lay == bl[r]):
                    raise SystemExit(f"self-check failed: rebuilt {nm} (layer {lay}) differs from the saved fv:{r} (layer {bl[r]})")
                log(f"self-check ok: {nm} equals the saved fv:{r} vector and layer {bl[r]}")


@torch.no_grad()
def digit_logprobs(prompt, vl, ll):
    """log P(digit 0..9) over the full vocabulary, whether the top-1 token is a digit, for each (vec, layer)."""
    n = len(vl)
    fv.add_vec = torch.stack([torch.zeros(fv.hidden, device=fv.dev) if v is None else v.to(fv.dev) for v in vl])
    fv.add_which = [-1 if v is None else l for v, l in zip(vl, ll)]
    lg = fv.logits(prompt, batch=n)
    fv.add_vec = None
    lp = torch.log_softmax(lg, -1)
    top = lg.argmax(-1)
    dig = torch.tensor(fv.digit_ids, device=lp.device)
    return lp[:, dig].cpu().numpy(), torch.isin(top, dig).cpu().numpy()


rng = random.Random(args.seed)
rows = []


def record(task, target, n, it, cond, alpha, layer, lp, isdig, extra):
    rows.append({"task": task, "target": target, "item": n, "cond": cond, "alpha": alpha, "layer": layer,
                 "answer": it["answer"], "matrix": "|".join("".join(map(str, r_)) for r_ in it["matrix"]) if "matrix" in it else "",
                 **{f"lp{d}": float(lp[d]) for d in range(10)}, "top_is_digit": bool(isdig), **extra})


# ---------- v1: recovery on corrupted context, fresh held-out items ----------
items_meta = []
for r in (rules_x + (["copy"] if "copy" in vecs else [])) * ("v1" in PARTS):
    excl_q, shots_seen = used1[r]
    new_item = (lambda: G.gen_copy_item(rng)) if r == "copy" else (lambda r=r: G.gen_item(r, rng))
    shot_m = (lambda: G.gen_copy_item(rng)["matrix"]) if r == "copy" else (lambda r=r: G.gen_matrix(r, rng))
    test, seen = [], set()
    for _ in range(20000):
        if len(test) >= args.n_rule:
            break
        it = new_item()
        k_ = key(it["matrix"])
        if k_ in excl_q or k_ in seen:
            continue
        seen.add(k_)
        test.append(it)
    names, vl, ll = ["none"], [None], [-1]
    for k in rules_x + (["copy"] if "copy" in vecs else []):
        names.append(f"fv:{k}"), vl.append(vecs[k]), ll.append(bl[k])
    for nm, (v, l_) in xv.items():
        names.append(nm), vl.append(v), ll.append(l_)
    if r in rules_x:
        for k in rules_x:
            names.append(f"shared:{k}"), vl.append(vecs_shared[k]), ll.append(bl[r])
        for j, hs in enumerate(rand_heads[r]):
            names.append(f"random{j}"), vl.append(fv.build(means[r], hs)), ll.append(bl[r])
    for nm, v in ctrl.items():
        if nm == "copy":
            continue
        names.append(f"ctrl:{nm}"), vl.append(v), ll.append(bl.get(nm, bl.get(r, L // 2)))
    for n, it in enumerate(test):
        shots = []
        while len(shots) < K:
            m = shot_m()
            if key(m) != key(it["matrix"]):
                shots.append(m)
        full, cor = G.build_prompt(it, shots, "full", rng), G.build_prompt(it, shots, "corrupted", rng)
        if cor is None:
            continue
        lpf, df = digit_logprobs(full, [None], [-1])
        lp, isd = digit_logprobs(cor, vl, ll)
        extra = {"full_correct": bool(df[0] and lpf[0].argmax() == it["answer"]), "seen_as_shot": key(it["matrix"]) in shots_seen}
        record("v1", r, n, it, "clean_full", 0.0, -1, lpf[0], df[0], extra)
        for nm, a, b, l_ in zip(names, lp, isd, ll):
            record("v1", r, n, it, nm, 1.0, l_, a, b, extra)
    log(f"v1 {r}: {len(test)} held-out items (space left after excluding train/valid queries), "
        f"{sum(key(i['matrix']) in shots_seen for i in test)} of them seen as a shot in extraction prompts")
    items_meta.append({"task": "v1", "target": r, "n": len(test)})

if "v2" in PARTS:
    # ---------- v2: cross-injection prog:d / plus:k, fresh held-out items ----------
    def prog_matrix(d):
        while True:
            m = G.gen_matrix("progression", rng)
            if m[0][1] - m[0][0] == d:
                return m


    names2 = [n for n in v2]
    for d in DS:
        excl_q, shots_seen = used2[d]
        test, seen = [], set()
        for _ in range(20000):
            if len(test) >= args.n_prog:
                break
            it = G.make_item("progression", prog_matrix(d))
            if it is None:
                continue
            k_ = key(it["matrix"])
            if k_ in excl_q or k_ in seen:
                continue
            seen.add(k_)
            test.append(it)
        for n, it in enumerate(test):
            shots = []
            while len(shots) < K:
                m = prog_matrix(d)
                if key(m) != key(it["matrix"]):
                    shots.append(m)
            full, cor = G.build_prompt(it, shots, "full", rng), G.build_prompt(it, shots, "corrupted", rng)
            if cor is None:
                continue
            lpf, df = digit_logprobs(full, [None], [-1])
            extra = {"full_correct": bool(df[0] and lpf[0].argmax() == it["answer"]), "seen_as_shot": key(it["matrix"]) in shots_seen}
            record("v2", f"prog:{d:+d}", n, it, "clean_full", 0.0, -1, lpf[0], df[0], extra)
            for a in (1.0, 3.0):
                vl = [None] + [v2[k] * a for k in names2]
                ll = [-1] + [bl2[k] for k in names2]
                lp, isd = digit_logprobs(cor, vl, ll)
                for nm, x, b, l_ in zip(["none"] + names2, lp, isd, ll):
                    record("v2", f"prog:{d:+d}", n, it, nm, a, l_, x, b, extra)
        log(f"v2 prog:{d:+d}: {len(test)} held-out items")
    for k in DS:
        xs = [x for x in range(G.LO, G.HI + 1) if G.ok(x + k)]
        for n in range(args.n_prog):
            pick = rng.sample(xs, 7)
            rws, q = [[x, x + k] for x in pick[:-1]], pick[-1]
            labs = None
            for _ in range(1000):
                lb = [r_[1] for r_ in rws]
                rng.shuffle(lb)
                if all(x + k != y for (x, _), y in zip(rws, lb)):
                    labs = lb
                    break
            if labs is None:
                continue
            it = {"answer": q + k, "matrix": [[q, q + k]]}
            full = "\n".join(G.fmt_row(r_) for r_ in rws) + f"\n[{q}] ["
            cor = "\n".join(G.fmt_row([x, y]) for (x, _), y in zip(rws, labs)) + f"\n[{q}] ["
            lpf, df = digit_logprobs(full, [None], [-1])
            extra = {"full_correct": bool(df[0] and lpf[0].argmax() == it["answer"]), "seen_as_shot": False}
            record("v2", f"plus:{k:+d}", n, it, "clean_full", 0.0, -1, lpf[0], df[0], extra)
            for a in (1.0, 3.0):
                vl = [None] + [v2[kk] * a for kk in names2]
                ll = [-1] + [bl2[kk] for kk in names2]
                lp, isd = digit_logprobs(cor, vl, ll)
                for nm, x, b, l_ in zip(["none"] + names2, lp, isd, ll):
                    record("v2", f"plus:{k:+d}", n, it, nm, a, l_, x, b, extra)
        log(f"v2 plus:{k:+d}: {args.n_prog} items")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(args.out, "items.csv.gz"), index=False, compression="gzip")
json.dump({"args": vars(args), "model": os.path.basename(args.model.rstrip("/")), "items": items_meta,
           "shared_heads": [list(map(int, h)) for h in shared_heads], "headsel": xmeta}, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
log(f"done, {len(df)} rows")
