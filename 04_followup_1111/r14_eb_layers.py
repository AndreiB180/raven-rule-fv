"""R1 + R4 (11/12 follow-up of E-B): frozen vectors only (v1 rule vectors, v_missing / v_perm3 from EB_missing).

Targets (corrupted context, alpha 1, new seed):
  distribute_three  200 held-out Latin-square items (as stats_eval.py)
  perm3             the E-B non-Latin variant (both constructions), matrices not used for v_perm3's train / valid
  perm3A            only construction A: context [x,z,y] [z,x,y], query [x,y,?]  (no row starts with y: the row lookup
                    of method.tex 3.1 is undefined; third column y, y: column completion undefined)
  perm3C            construction C: context [z,x,y] [z,y,x], query [x,y,?]  (no row starts with x or y: lookup undefined
                    for either key; third column y, x)
Conditions per item: no vector; every vector at its own layer (fv:<name>); every vector at each layer Lc-4 .. Lc+2
(lay<off>:<name>, Lc = layer of v_dist3 for the dist3 target, of v_perm3 for the perm3 targets); three random-head
vectors (target task's head means) at Lc. Per-item log P of the ten digits.
"""
import argparse
import itertools
import json
import os
import random

import pandas as pd
import torch

from fu_common import FV, G, K as K_MAT, Log, digit_lp, heldout_items, key, lp_cols, mstr, rebuild_v1, shots_for

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--v1", required=True)
p.add_argument("--eb", required=True, help="EB_missing run dir (missing_state.pt, config.json)")
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=3100)
p.add_argument("--n", type=int, default=200)
args = p.parse_args()
log = Log(args.out)


# ---------- replay of eb_missing.py's data generation up to the perm3 split (no model needed) ----------
def eb_perm3_split(seed=3000, K=4, n=(200, 120, 200)):
    rng = random.Random(seed)
    combos = [(frozenset(s), a) for s in itertools.combinations(range(1, 10), 3) for a in s]
    random.Random(seed + 1).shuffle(combos)
    n_c = len(combos)
    SPLIT = {"train": combos[: int(0.4 * n_c)], "valid": combos[int(0.4 * n_c): int(0.6 * n_c)], "test": combos[int(0.6 * n_c):]}

    def miss_row(combo=None):
        if combo is None:
            S = rng.sample(range(1, 10), 3)
            a = rng.choice(S)
        else:
            S, a = list(combo[0]), combo[1]
            rng.shuffle(S)
        g = [x for x in S if x != a]
        rng.shuffle(g)
        return {"S": S, "g": g, "answer": a}

    def miss_item(split):
        q = miss_row(rng.choice(SPLIT[split]))
        while True:
            ex = [miss_row() for _ in range(K)]
            if all((set(e["S"]), e["answer"]) != (set(q["S"]), q["answer"]) for e in ex) and (K < 2 or len({e["answer"] for e in ex}) > 1):
                break
        for _ in range(1000):
            labs = [e["answer"] for e in ex]
            rng.shuffle(labs)
            if all(l != e["answer"] for l, e in zip(labs, ex)):
                break

    for split, m in zip(("train", "valid", "test"), n):
        for _ in range(m):
            miss_item(split)

    def perm3_matrix():
        x, y, z = rng.sample(range(1, 10), 3)
        ctx = rng.choice([[[x, z, y], [z, x, y]], [[y, z, x], [z, y, x]]])
        rng.shuffle(ctx)
        return ctx + [[x, y, z]]

    pm = {}
    for _ in range(20000):
        m = perm3_matrix()
        pm.setdefault(key(m), m)
    pm = list(pm.values())
    rng.shuffle(pm)
    c0 = min(n[0], int(0.4 * len(pm)))
    c1 = c0 + min(n[1], int(0.2 * len(pm)))
    return pm[:c0], pm[c0:c1], pm[c1:c1 + n[2]]


tr, va, te = eb_perm3_split()
cfg = json.load(open(os.path.join(args.eb, "config.json")))
q_saved = cfg["example"]["perm3"]["full"].split("\n\n")[-1]
if G.fmt_matrix(te[0][:2], te[0][2][:2]) != q_saved:
    raise SystemExit("replay of the E-B perm3 split does not reproduce the saved first test item")
log(f"E-B perm3 split replayed (first test item matches config.json): {len(tr)} train, {len(va)} valid matrices excluded")
excl_p3 = {key(m) for m in tr + va}

fv = FV(args.model)
L, H = fv.L, fv.H
rng = random.Random(args.seed)
s1 = torch.load(os.path.join(args.v1, "fv_state.pt"))
eb = torch.load(os.path.join(args.eb, "missing_state.pt"))
vecs = {r: (s1["vecs"][r].to(fv.dev), int(s1["best_layer"][r])) for r in ("distribute_three", "constant", "progression", "copy") if r in s1["vecs"]}
for t in ("missing", "perm3"):
    vecs[t] = (eb[t]["vec"].to(fv.dev), int(eb[t]["layer"]))
means_of = {"distribute_three": s1["means"]["distribute_three"], "perm3": eb["perm3"]["means"]}
g = torch.Generator().manual_seed(args.seed)
rand_heads = [[(i // H, i % H) for i in torch.randperm(L * H, generator=g)[:10].tolist()] for _ in range(3)]


def lookup_last(m):
    """method.tex 3.1: the context row of the query matrix that starts with the last query cell; its second cell (None if no such row)."""
    r = [row for row in m[:2] if row[0] == m[2][1]]
    return r[0][1] if r else None


def lookup_first(m):
    r = [row for row in m[:2] if row[0] == m[2][0]]
    return r[0][1] if r else None


def matA():
    x, y, z = rng.sample(range(1, 10), 3)
    ctx = [[x, z, y], [z, x, y]]
    rng.shuffle(ctx)
    return ctx + [[x, y, z]]


def matB():
    x, y, z = rng.sample(range(1, 10), 3)
    ctx = [[y, z, x], [z, y, x]]
    rng.shuffle(ctx)
    return ctx + [[x, y, z]]


def matC():
    x, y, z = rng.sample(range(1, 10), 3)
    ctx = [[z, x, y], [z, y, x]]
    rng.shuffle(ctx)
    return ctx + [[x, y, z]]


def matAB():
    return matA() if rng.random() < 0.5 else matB()


def as_item(m):
    return {"rule": "distribute_three", "alt": None, "matrix": m, "answer": m[2][2], "preds": {}}


def with_prompts(it, shot_m):
    shots = shots_for(it, shot_m, K_MAT)
    it = dict(it)
    it["full"], it["corrupted"] = G.build_prompt(it, shots, "full", rng), G.build_prompt(it, shots, "corrupted", rng)
    return it


used1 = rebuild_v1()
targets = {}
d3 = heldout_items(lambda: G.gen_item("distribute_three", rng), used1["distribute_three"][0], args.n)
targets["distribute_three"] = ([with_prompts(i, lambda: G.gen_matrix("distribute_three", rng)) for i in d3], "distribute_three")
for nm, mk in (("perm3", matAB), ("perm3A", matA), ("perm3C", matC)):
    its = heldout_items(lambda mk=mk: as_item(mk()), excl_p3, args.n)
    targets[nm] = ([with_prompts(i, mk) for i in its], "perm3")
# construction checks
for it in targets["perm3A"][0]:
    m = it["matrix"]
    assert lookup_last(m) is None and lookup_first(m) == it["answer"] and m[0][2] == m[1][2] != it["answer"]
for it in targets["perm3C"][0]:
    m = it["matrix"]
    assert lookup_last(m) is None and lookup_first(m) is None and {m[0][2], m[1][2]} == set(m[2][:2])
json.dump({"args": vars(args), "example": {t: {v: its[0][v] for v in ("full", "corrupted", "answer")} for t, (its, _) in targets.items()},
           "n": {t: len(its) for t, (its, _) in targets.items()}}, open(os.path.join(args.out, "config.json"), "w"), indent=1)

rows = []
for tgt, (items, src) in targets.items():
    Lc = vecs[src][1]
    names, vl, ll = ["none"], [None], [-1]
    for k, (v, l) in vecs.items():
        names.append(f"fv:{k}"), vl.append(v), ll.append(l)
    for off in range(-4, 3):
        if 0 <= Lc + off < L:
            for k, (v, l) in vecs.items():
                names.append(f"lay{off:+d}:{k}"), vl.append(v), ll.append(Lc + off)
    for j, rh in enumerate(rand_heads):
        names.append(f"random{j}"), vl.append(fv.build(means_of[src], rh)), ll.append(Lc)
    for n, it in enumerate(items):
        if it["corrupted"] is None:
            continue
        lpf, df, _ = digit_lp(fv, it["full"], 1, [None], [-1])
        m = it["matrix"]
        base = {"target": tgt, "item": n, "answer": it["answer"], "matrix": mstr(m), "full_correct": bool(df[0] and lpf[0].argmax() == it["answer"]),
                "lookup_last": -1 if lookup_last(m) is None else lookup_last(m), "lookup_first": -1 if lookup_first(m) is None else lookup_first(m)}
        rows.append({**base, "cond": "clean_full", "layer": -1, **lp_cols(lpf[0]), "top_is_digit": bool(df[0])})
        lp, isd, _ = digit_lp(fv, it["corrupted"], len(names), vl, ll)
        for nm, l, x, b in zip(names, ll, lp, isd):
            rows.append({**base, "cond": nm, "layer": l, **lp_cols(x), "top_is_digit": bool(b)})
    log(f"target {tgt}: {len(items)} items x {len(names)} conditions (centre layer {Lc})")
pd.DataFrame(rows).to_csv(os.path.join(args.out, "items.csv.gz"), index=False, compression="gzip")
json.dump({"args": vars(args), "model": os.path.basename(args.model.rstrip("/")), "own_layer": {k: l for k, (v, l) in vecs.items()},
           "norm": {k: float(v.norm()) for k, (v, l) in vecs.items()}, "centre": {t: vecs[s][1] for t, (_, s) in targets.items()},
           "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "elapsed_s": __import__("time").time() - log.t0}, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
log(f"done, {len(rows)} rows")
