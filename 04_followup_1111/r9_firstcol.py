"""R9 (11/12): set completion against the "first-column reading" (output the value among the first cells of the two
context rows that is not in the query row). On Latin squares and on the R4 variants A and C that reading equals the
answer. Here the context rows all start with a query-row value, so the reading is undefined:
  D3  context [y,x,z] [y,z,x], query [x,y,?]   first-key lookup undefined, last-key lookup ambiguous (x or z),
                                                third-column completion gives y
  D1  context [x,z,y] [y,x,z], query [x,y,?]   last-key lookup gives x, third-column completion gives x,
                                                first-key lookup happens to give z
Shots: complete matrices of the same construction. Corrupted context, alpha 1, frozen vectors:
none; v_dist3 at its own layer L*; v_constant / v_progression / v_copy at L*; a random direction with |v_dist3| at L*
(redrawn per item); v_perm3 at its own layer (reference). Per item: log P of the ten digits, the top-1 token, and the
answer each reading predicts (-1 = undefined).
"""
import argparse
import json
import os
import random

import pandas as pd
import torch

from fu_common import FV, G, K as K_MAT, Log, digit_lp, heldout_items, lp_cols, mstr, shots_for

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--v1", required=True)
p.add_argument("--eb", required=True)
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=3300)
p.add_argument("--n", type=int, default=200)
args = p.parse_args()
log = Log(args.out)
rng = random.Random(args.seed)


def mat(kind):
    x, y, z = rng.sample(range(1, 10), 3)
    ctx = {"D3": [[y, x, z], [y, z, x]], "D1": [[x, z, y], [y, x, z]]}[kind]
    rng.shuffle(ctx)
    return ctx + [[x, y, z]]


def readings(m):
    """Answer predicted by every reading for the query matrix m (-1 = undefined)."""
    c0, c1, (x, y, z) = m[0], m[1], m[2]
    sset = (set(c0) - {x, y}).pop()
    fc = [r[0] for r in (c0, c1) if r[0] not in (x, y)]
    last = [r[1] for r in (c0, c1) if r[0] == y]
    first = [r[1] for r in (c0, c1) if r[0] == x]
    col = set(c0) - {c0[2], c1[2]}
    return {"r_set": sset, "r_firstcol": fc[0] if len(set(fc)) == 1 else -1, "r_lookup_last_1st": last[0] if last else -1,
            "r_lookup_last_n": len(last), "r_lookup_last_other": last[1] if len(last) > 1 else -1,
            "r_lookup_first": first[0] if len(first) == 1 else -1, "r_col3": col.pop() if len(col) == 1 else -1}


def as_item(m):
    return {"rule": "distribute_three", "alt": None, "matrix": m, "answer": m[2][2], "preds": {}}


data = {}
for kind in ("D3", "D1"):
    its = heldout_items(lambda kind=kind: as_item(mat(kind)), set(), args.n)
    out = []
    for it in its:
        shots = shots_for(it, lambda kind=kind: mat(kind), K_MAT)
        it = dict(it)
        it["full"], it["corrupted"] = G.build_prompt(it, shots, "full", rng), G.build_prompt(it, shots, "corrupted", rng)
        it["read"] = readings(it["matrix"])
        r, (x, y, z) = it["read"], it["matrix"][2]
        assert r["r_set"] == z == it["answer"] and r["r_firstcol"] == -1
        if kind == "D3":
            assert r["r_lookup_first"] == -1 and r["r_lookup_last_n"] == 2 and {r["r_lookup_last_1st"], r["r_lookup_last_other"]} == {x, z} and r["r_col3"] == y
        else:
            assert r["r_lookup_first"] == z and r["r_lookup_last_n"] == 1 and r["r_lookup_last_1st"] == x and r["r_col3"] == x
        for sm in shots:                                   # shots: same construction, so the reading is undefined there too
            assert readings(sm)["r_firstcol"] == -1
        out.append(it)
    data[kind] = out
log("constructions verified on every item (first-column reading undefined; lookups and column completion as tabulated)")
json.dump({"args": vars(args), "example": {k: {"full": v[0]["full"], "corrupted": v[0]["corrupted"], "answer": v[0]["answer"], **v[0]["read"]} for k, v in data.items()}},
          open(os.path.join(args.out, "config.json"), "w"), indent=1)

fv = FV(args.model)
s1 = torch.load(os.path.join(args.v1, "fv_state.pt"))
eb = torch.load(os.path.join(args.eb, "missing_state.pt"))
v_d3, Ls = s1["vecs"]["distribute_three"].to(fv.dev), int(s1["best_layer"]["distribute_three"])
cand = [("v_dist3", v_d3, Ls)] + [(f"v_{r}@L*", s1["vecs"][r].to(fv.dev), Ls) for r in ("constant", "progression", "copy") if r in s1["vecs"]] + \
       [("v_perm3", eb["perm3"]["vec"].to(fv.dev), int(eb["perm3"]["layer"]))]
dig = fv.digit_ids
rows = []
for kind, items in data.items():
    for n, it in enumerate(items):
        if it["corrupted"] is None:
            continue
        rnd = torch.randn(fv.hidden, generator=torch.Generator().manual_seed(90_000 + n)).to(fv.dev)
        rnd = rnd / rnd.norm() * v_d3.norm()
        names = ["none"] + [c[0] for c in cand] + ["random_dir"]
        vl, ll = [None] + [c[1] for c in cand] + [rnd], [-1] + [c[2] for c in cand] + [Ls]
        lpf, df, topf = digit_lp(fv, it["full"], 1, [None], [-1])
        lp, isd, top = digit_lp(fv, it["corrupted"], len(vl), vl, ll)
        x, y, z = it["matrix"][2]
        base = {"construction": kind, "item": n, "matrix": mstr(it["matrix"]), "answer": z, "q0": x, "q1": y, **it["read"],
                "full_correct": bool(df[0] and lpf[0].argmax() == z)}

        def cat(t, isdig):
            if not isdig:
                return "non_digit"
            d = dig.index(t)
            return "set" if d == z else "q0" if d == x else "q1" if d == y else "other"

        rows.append({**base, "cond": "clean_full", "layer": -1, "top_cat": cat(topf[0], df[0]), **lp_cols(lpf[0]), "top_is_digit": bool(df[0])})
        for nm, l, a, b, t in zip(names, ll, lp, isd, top):
            rows.append({**base, "cond": nm, "layer": l, "top_cat": cat(t, b), **lp_cols(a), "top_is_digit": bool(b)})
    log(f"{kind}: {len(items)} items x {len(names)} conditions")
df = pd.DataFrame(rows)
df.to_csv(os.path.join(args.out, "items.csv.gz"), index=False, compression="gzip")
for kind in data:
    g = df[df.construction == kind]
    log(f"{kind}: full-context accuracy {g[g.cond == 'clean_full'].full_correct.mean():.3f}; set-answer rate (items solved in full context): " +
        " | ".join(f"{c} {(x.top_cat == 'set').mean():.2f}" for c, x in g[g.full_correct & (g.cond != 'clean_full')].groupby("cond", sort=False)))
json.dump({"args": vars(args), "model": os.path.basename(args.model.rstrip("/")), "L_star": Ls, "norm_dist3": float(v_d3.norm()), "layer_perm3": int(eb["perm3"]["layer"]),
           "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "elapsed_s": __import__("time").time() - log.t0}, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
log("done")
