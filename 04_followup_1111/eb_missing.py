"""E-B  Is the dist3 vector a generic "fill in the missing element" operation?

Explicit missing-element task without any matrix structure: one row = a three-element set, two of its elements, and the
third one as the answer (digits 1..9, one answer token). Three surface formats (--fmt), K solved rows then the query row:
  brace   {3,7,5} - {7,3} = {5}
  words   all: 3, 7, 5; have: 7, 3; missing: (5)
  list    3 7 5 | 7 3 | <5>
  corrupted = answers of the solved rows shuffled so that every solved row is wrong; zero = query row only.
perm3: a non-Latin-square variant of dist3. Rows are permutations of one set, but the two context rows of every matrix
  end in the same value, so the third column is not a Latin column and "the value missing from the column" is not
  defined; the answer is the element missing from the query row. Same bracket syntax as the matrix prompts.
--phase beh   accuracy of every format at K in --Ks (full / corrupted / zero) + perm3 + dist3, tokenisation check
--phase main  extract v_missing and v_perm3 with the rule_fv.py pipeline (means on full prompts answered correctly,
              exact CIE on corrupted prompts, top-10 heads, layer chosen on valid), then cross-inject: every vector
              (missing, perm3, v1 dist3 / constant / progression / copy, random heads) into corrupted dist3 items,
              corrupted and zero-context missing items, corrupted perm3 items. Per-item digit log-probabilities are saved.
Train / valid / test of the missing task are disjoint in (set, answer); dist3 test items are held out from rule_fv.py's
train / valid queries as in stats_eval.py.
"""
import argparse
import itertools
import json
import os
import random

import numpy as np
import pandas as pd
import torch

from fu_common import FV, G, K as K_MAT, Log, digit_lp, extract_task, heldout_items, key, lp_cols, mstr, rebuild_v1, shots_for

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--v1", required=True)
p.add_argument("--out", required=True)
p.add_argument("--phase", default="main", choices=["beh", "main"])
p.add_argument("--fmt", default="brace")
p.add_argument("--K", type=int, default=4, help="solved rows of the missing task")
p.add_argument("--Ks", default="2,4")
p.add_argument("--seed", type=int, default=3000)
p.add_argument("--n_train", type=int, default=200)
p.add_argument("--n_valid", type=int, default=120)
p.add_argument("--n_test", type=int, default=200)
p.add_argument("--alphas", default="1,2")
args = p.parse_args()
log = Log(args.out)
fv = FV(args.model)
L, H = fv.L, fv.H
rng = random.Random(args.seed)

FMTS = {
    "brace": (lambda S, g: f"{{{S[0]},{S[1]},{S[2]}}} - {{{g[0]},{g[1]}}} = {{", "}"),
    "words": (lambda S, g: f"all: {S[0]}, {S[1]}, {S[2]}; have: {g[0]}, {g[1]}; missing: (", ")"),
    "list": (lambda S, g: f"{S[0]} {S[1]} {S[2]} | {g[0]} {g[1]} | <", ">"),
}

# ---------- missing task ----------
combos = [(frozenset(s), a) for s in itertools.combinations(range(1, 10), 3) for a in s]
random.Random(args.seed + 1).shuffle(combos)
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


def miss_item(split, fmt, k):
    row, close = FMTS[fmt]
    q = miss_row(rng.choice(SPLIT[split]))
    while True:
        ex = [miss_row() for _ in range(k)]
        if all((set(e["S"]), e["answer"]) != (set(q["S"]), q["answer"]) for e in ex) and (k < 2 or len({e["answer"] for e in ex}) > 1):
            break
    qs = row(q["S"], q["g"])
    full = "\n".join([row(e["S"], e["g"]) + f"{e['answer']}{close}" for e in ex] + [qs])
    cor = None
    for _ in range(1000):
        labs = [e["answer"] for e in ex]
        rng.shuffle(labs)
        if all(l != e["answer"] for l, e in zip(labs, ex)):
            cor = "\n".join([row(e["S"], e["g"]) + f"{l}{close}" for l, e in zip(labs, ex)] + [qs])
            break
    return {"answer": q["answer"], "tid": fv.answer_token(q["answer"]), "full": full, "corrupted": cor, "zero": qs,
            "desc": "".join(map(str, q["S"])) + "-" + "".join(map(str, q["g"]))}


# ---------- perm3 (non-Latin dist3 variant) ----------
def perm3_matrix():
    x, y, z = rng.sample(range(1, 10), 3)
    ctx = rng.choice([[[x, z, y], [z, x, y]], [[y, z, x], [z, y, x]]])
    rng.shuffle(ctx)
    return ctx + [[x, y, z]]


def perm3_item():
    m = perm3_matrix()
    return {"rule": "distribute_three", "alt": None, "matrix": m, "answer": m[2][2], "preds": {}}


def mat_prompts(it, shot_m):
    shots = shots_for(it, shot_m, K_MAT)
    it = dict(it)
    it["full"], it["corrupted"] = G.build_prompt(it, shots, "full", rng), G.build_prompt(it, shots, "corrupted", rng)
    it["zero"] = G.build_prompt(it, shots, "zero", rng)
    it["tid"], it["desc"] = fv.answer_token(it["answer"]), mstr(it["matrix"])
    return it


def tok_ok(it):
    """prompt + answer tokenises as prompt tokens + the bare digit token (what the experiments rely on)."""
    a = fv.tok(it["full"], add_special_tokens=False).input_ids
    b = fv.tok(it["full"] + str(it["answer"]), add_special_tokens=False).input_ids
    return b == a + [it["tid"]]


def acc(items, v):
    xs = [fv.logits(i[v]).argmax(-1).item() == i["tid"] for i in items if i[v] is not None]
    return float(np.mean(xs)), len(xs)


used1 = rebuild_v1()
if args.phase == "beh":
    rows = []
    for fmt in FMTS:
        for k in [int(x) for x in args.Ks.split(",")]:
            its = [miss_item("test", fmt, k) for _ in range(args.n_test)]
            bad = sum(not tok_ok(i) for i in its)
            r = {"task": f"missing:{fmt}", "K": k, "tok_fail": bad, "example": its[0]["full"] + str(its[0]["answer"])}
            for v in ("full", "corrupted", "zero"):
                r[v], r["n"] = acc(its, v)
            rows.append(r)
            log(f"missing:{fmt} K={k}: full={r['full']:.3f} corrupted={r['corrupted']:.3f} zero={r['zero']:.3f} tok_fail={bad}")
    for nm, mk, sm in (("perm3", perm3_item, perm3_matrix), ("distribute_three", lambda: G.gen_item("distribute_three", rng),
                                                          lambda: G.gen_matrix("distribute_three", rng))):
        its = [mat_prompts(mk(), sm) for _ in range(args.n_test)]
        r = {"task": nm, "K": K_MAT, "tok_fail": sum(not tok_ok(i) for i in its), "example": its[0]["full"] + str(its[0]["answer"])}
        for v in ("full", "corrupted", "zero"):
            r[v], r["n"] = acc(its, v)
        rows.append(r)
        log(f"{nm}: full={r['full']:.3f} corrupted={r['corrupted']:.3f} zero={r['zero']:.3f}")
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "behavior.csv"), index=False)
    log("done")
    raise SystemExit

# ---------- main: extraction ----------
s1 = torch.load(os.path.join(args.v1, "fv_state.pt"))
vecs = {r: (s1["vecs"][r].to(fv.dev), s1["best_layer"][r]) for r in ("distribute_three", "constant", "progression", "copy") if r in s1["vecs"]}
data = {"missing": {s: [miss_item(s, args.fmt, args.K) for _ in range(n)] for s, n in (("train", args.n_train), ("valid", args.n_valid), ("test", args.n_test))}}
assert all(tok_ok(i) for sp in data["missing"].values() for i in sp), "answer is not a single bare digit token after the prompt"
# perm3: split by query matrix
pm = {}
for _ in range(20000):
    it = perm3_item()
    pm.setdefault(key(it["matrix"]), it)
pm = list(pm.values())
rng.shuffle(pm)
cut = [min(args.n_train, int(0.4 * len(pm))), min(args.n_train, int(0.4 * len(pm))) + min(args.n_valid, int(0.2 * len(pm)))]
data["perm3"] = {"train": [mat_prompts(i, perm3_matrix) for i in pm[: cut[0]]], "valid": [mat_prompts(i, perm3_matrix) for i in pm[cut[0]: cut[1]]],
                 "test": [mat_prompts(i, perm3_matrix) for i in pm[cut[1]: cut[1] + args.n_test]]}
d3 = heldout_items(lambda: G.gen_item("distribute_three", rng), used1["distribute_three"][0], args.n_test)
data["distribute_three"] = {"test": [mat_prompts(i, lambda: G.gen_matrix("distribute_three", rng)) for i in d3]}
json.dump({"args": vars(args), "example": {t: {v: sp["test"][0][v] for v in ("full", "corrupted", "zero", "answer")} for t, sp in data.items()},
           "n": {t: {s: len(x) for s, x in sp.items()} for t, sp in data.items()}}, open(os.path.join(args.out, "config.json"), "w"), indent=1)
state, sweep = {}, []
for t in ("missing", "perm3"):
    ex = extract_task(fv, data[t]["train"], data[t]["valid"], log, t)
    state[t] = ex
    sweep += ex["sweep"]
    vecs[t] = (ex["vec"], ex["layer"])
pd.DataFrame(sweep).to_csv(os.path.join(args.out, "layer_sweep.csv"), index=False)
torch.save({t: {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in ex.items() if k != "sweep"} for t, ex in state.items()},
           os.path.join(args.out, "missing_state.pt"))
means_of = {"missing": state["missing"]["means"], "perm3": state["perm3"]["means"], "distribute_three": s1["means"]["distribute_three"]}
g = torch.Generator().manual_seed(args.seed)
rand_heads = [[(i // H, i % H) for i in torch.randperm(L * H, generator=g)[:10].tolist()] for _ in range(3)]

# ---------- cross-injection ----------
alphas = [float(a) for a in args.alphas.split(",")]
rows = []
for tgt, src, variants in (("distribute_three", "distribute_three", ("corrupted",)), ("missing", "missing", ("corrupted", "zero")),
                           ("perm3", "perm3", ("corrupted",))):
    own_l = vecs[src][1]
    cand = [(f"fv:{k}", v, l) for k, (v, l) in vecs.items()] + [(f"fvT:{k}", v, own_l) for k, (v, l) in vecs.items() if l != own_l] + \
           [(f"random{j}", fv.build(means_of[src], rh), own_l) for j, rh in enumerate(rand_heads)]
    names, vl, ll, al = ["none"], [None], [-1], [0.0]
    for a in alphas:
        for nm, v, l in cand:
            names.append(nm), vl.append(v * a), ll.append(l), al.append(a)
    for n, it in enumerate(data[tgt]["test"]):
        lpf, df, _ = digit_lp(fv, it["full"], 1, [None], [-1])
        fc = bool(df[0] and lpf[0].argmax() == it["answer"])
        base = {"target": tgt, "item": n, "answer": it["answer"], "desc": it["desc"], "full_correct": fc}
        rows.append({**base, "variant": "full", "cond": "clean_full", "alpha": 0.0, "layer": -1, **lp_cols(lpf[0]), "top_is_digit": bool(df[0])})
        for var in variants:
            if it[var] is None:
                continue
            lp, isd, _ = digit_lp(fv, it[var], len(names), vl, ll)
            for nm, a, l, x, b in zip(names, al, ll, lp, isd):
                rows.append({**base, "variant": var, "cond": nm, "alpha": a, "layer": l, **lp_cols(x), "top_is_digit": bool(b)})
    log(f"cross target {tgt}: {len(data[tgt]['test'])} items x {len(names)} conditions x {variants}")
pd.DataFrame(rows).to_csv(os.path.join(args.out, "items.csv.gz"), index=False, compression="gzip")


def jac(a, b):
    a, b = set(map(tuple, a)), set(map(tuple, b))
    return len(a & b) / len(a | b)


hs = {**{k: s1["heads"][k] for k in s1["heads"]}, **{t: state[t]["heads"] for t in state}}
json.dump({"args": vars(args), "model": os.path.basename(args.model.rstrip("/")),
           "heads": {k: [list(map(int, h)) for h in v] for k, v in hs.items()},
           "best_layer": {k: int(l) for k, (v, l) in vecs.items()}, "norm": {k: float(v.norm()) for k, (v, l) in vecs.items()},
           "valid_full_acc": {t: state[t]["valid_full_acc"] for t in state},
           "jaccard": {f"{a}|{b}": jac(hs[a], hs[b]) for a in hs for b in hs if a < b},
           "cos_cie": {f"{a}|{b}": float(np.corrcoef(state[a]["cie"].mean(0).flatten().numpy(), s1["cies"][b].mean(0).flatten().numpy())[0, 1])
                       for a in state for b in s1["cies"]},
           "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "elapsed_s": __import__("time").time() - log.t0},
          open(os.path.join(args.out, "meta.json"), "w"), indent=1)
log(f"done, {len(rows)} rows")
