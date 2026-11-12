"""Progression diagnostics (pilot v2): is the progression vector weak because it pools over d,
and is it just the +k / successor mechanism?

Prompts here are d-consistent: the K solved matrices and the query matrix share the same d.
  prog:pooled  head means over prompts of all four d (equal mix), heads = top-k of the pooled CIE
  prog:d       head means over prompts with that d only; two head sets: the pooled heads
               ("same heads, d-specific content") and its own CIE heads
  plus:k       +k task in the same bracket syntax, rows "[x] [x+k]" (n_rows context rows, then "[q] [");
               corrupted = second cells shuffled across rows until no row obeys x+k (Hu et al. 2026 style)
Outputs
  cross.csv       every vector x every target (corrupted test prompts of prog:d and plus:k), plus alpha sweep
  heads.json      top-k heads per vector source; cie_corr.csv: correlation of CIE maps over all heads
  errors.csv      what the model answers on corrupted progression prompts without any vector
  transplant.csv  dist3|prog ambiguous items (Webb Fig. 2d), full context K=0 and K=2: inject the
                  d-matched progression / +k vector at strength alpha, does the answer flip to a+3d?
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
p.add_argument("--out", required=True)
p.add_argument("--K", type=int, default=2)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--n_train", type=int, default=120)
p.add_argument("--n_valid", type=int, default=80)
p.add_argument("--n_test", type=int, default=120)
p.add_argument("--n_mean", type=int, default=100)
p.add_argument("--n_cie", type=int, default=40)
p.add_argument("--n_rows", type=int, default=6, help="context rows of the +k task")
p.add_argument("--k_main", type=int, default=10)
p.add_argument("--alphas", default="1,2,3,4")
p.add_argument("--t_alphas", default="0,1,2,3,4,6")
p.add_argument("--n_amb", type=int, default=100)
p.add_argument("--v1", default="", help="v1 run dir, for the dist3/const head sets in the overlap table")
p.add_argument("--antonym_cie", default="")
p.add_argument("--cie", default="exact", choices=["exact", "atp"], help="atp: attribution-patching estimate (32B)")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
t0 = time.time()


def log(m):
    line = f"[{time.time() - t0:7.1f}s] {m}"
    print(line, flush=True)
    open(os.path.join(args.out, "log.txt"), "a").write(line + "\n")


fv = FV(args.model)
L, H = fv.L, fv.H
rng = random.Random(args.seed)
torch.manual_seed(args.seed)
DS = [-2, -1, 1, 2]


# ---------- data ----------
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


def prog_prompts(it, d):
    shots = [prog_matrix(d) for _ in range(args.K)]
    it = dict(it, d=d)
    for v in ("full", "corrupted", "zero"):
        it[v] = G.build_prompt(it, shots, v, rng)
    it["tid"] = fv.answer_token(it["answer"])
    return it


def plus_item(k):
    xs = [x for x in range(G.LO, G.HI + 1) if G.ok(x + k)]
    pick = rng.sample(xs, args.n_rows + 1)
    rows, q = [[x, x + k] for x in pick[:-1]], pick[-1]
    full = "\n".join(G.fmt_row(r) for r in rows) + f"\n[{q}] ["
    cor = None
    for _ in range(1000):
        labs = [r[1] for r in rows]
        rng.shuffle(labs)
        if all(x + k != y for (x, _), y in zip(rows, labs)):
            cor = "\n".join(G.fmt_row([x, y]) for (x, _), y in zip(rows, labs)) + f"\n[{q}] ["
            break
    return {"k": k, "full": full, "corrupted": cor, "zero": f"[{q}] [", "answer": q + k, "tid": fv.answer_token(q + k)}


def split(make, n_tr, n_va, n_te):
    return {"train": [make() for _ in range(n_tr)], "valid": [make() for _ in range(n_va)], "test": [make() for _ in range(n_te)]}


tasks = {}
for d in DS:
    tasks[f"prog:{d:+d}"] = split(lambda d=d: prog_prompts(prog_item(d), d), args.n_train, args.n_valid, args.n_test)
for k in DS:
    tasks[f"plus:{k:+d}"] = split(lambda k=k: plus_item(k), args.n_train, args.n_valid, args.n_test)
json.dump({"args": vars(args), "example": {t: tasks[t]["test"][0] for t in tasks}}, open(os.path.join(args.out, "config.json"), "w"),
          indent=1, default=str)


def top1(prompt):
    return fv.logits(prompt).argmax(-1).item()


beh = []
for t, sp in tasks.items():
    for s, its in sp.items():
        for it in its:
            it["ok_full"] = top1(it["full"]) == it["tid"]
            if s == "test":
                it["cor_top"] = top1(it["corrupted"]) if it["corrupted"] else None
                it["ok_zero"] = top1(it["zero"]) == it["tid"]
    te = sp["test"]
    beh.append({"task": t, "full": np.mean([i["ok_full"] for i in te]),
                "corrupted": np.mean([i["cor_top"] == i["tid"] for i in te if i["corrupted"]]),
                "zero": np.mean([i["ok_zero"] for i in te])})
    log(f"behaviour {t}: full={beh[-1]['full']:.3f} corrupted={beh[-1]['corrupted']:.3f} zero={beh[-1]['zero']:.3f}")
pd.DataFrame(beh).to_csv(os.path.join(args.out, "behavior.csv"), index=False)

# ---------- error analysis: what does the model say on corrupted progression prompts? ----------
err = []
tok2d = {tid: d for d, tid in enumerate(fv.digit_ids)}
for d in DS:
    for it in tasks[f"prog:{d:+d}"]["test"]:
        if not it["corrupted"]:
            continue
        m = it["matrix"]
        q0, q1 = m[2][0], m[2][1]
        # labels of the query matrix's two context rows after shuffling = the digits before "]\n" of rows 2 and 3 of the last block
        rows = [r for r in it["corrupted"].split("\n\n")[-1].split("\n")[:2]]
        labs = [int(r.split("] [")[-1].strip("[]")) for r in rows]
        all_labs = [int(r.split("] [")[-1].strip("[]")) for b in it["corrupted"].split("\n\n") for r in b.split("\n")
                    if r.count("[") == 3 and not r.endswith("[")]
        pd_ = tok2d.get(it["cor_top"], -1)
        cat = ("correct" if pd_ == it["answer"] else "copy_q1" if pd_ == q1 else "copy_q0" if pd_ == q0
               else "label_row_above" if pd_ == labs[1] else "label_row_2above" if pd_ == labs[0]
               else "other_label" if pd_ in all_labs else "other")
        err.append({"d": d, "pred": pd_, "answer": it["answer"], "cat": cat})
pd.DataFrame(err).to_csv(os.path.join(args.out, "errors.csv"), index=False)
log("errors: " + pd.DataFrame(err).cat.value_counts(normalize=True).round(3).to_dict().__repr__())

# ---------- means, CIE, vectors ----------
means, cies = {}, {}
for t, sp in tasks.items():
    tr = [i for i in sp["train"] if i["ok_full"]][: args.n_mean]
    va = [i for i in sp["valid"] if i["ok_full"] and i["corrupted"]]
    means[t] = fv.head_means([i["full"] for i in tr])
    cies[t] = (fv.cie if args.cie == "exact" else fv.cie_atp)([i["corrupted"] for i in va[: args.n_cie]], [i["tid"] for i in va[: args.n_cie]], means[t])
    log(f"cie {t}: n_mean={len(tr)} n_cie={min(len(va), args.n_cie)} max={cies[t].mean(0).max():.3f}")
prog_tasks = [f"prog:{d:+d}" for d in DS]
plus_tasks = [f"plus:{k:+d}" for k in DS]
means["prog:pooled"] = torch.stack([means[t] for t in prog_tasks]).mean(0)
cies["prog:pooled"] = torch.cat([cies[t] for t in prog_tasks])
means["plus:pooled"] = torch.stack([means[t] for t in plus_tasks]).mean(0)
cies["plus:pooled"] = torch.cat([cies[t] for t in plus_tasks])
cm = {t: c.mean(0) for t, c in cies.items()}
heads = {t: fv.top_heads(cm[t], args.k_main) for t in cm}
vecs = {}
for t in cm:
    vecs[t] = fv.build(means[t], heads[t])                       # own heads
for d in DS:                                                     # pooled progression heads, d-specific content
    vecs[f"prog:{d:+d}@pooledheads"] = fv.build(means[f"prog:{d:+d}"], heads["prog:pooled"])
g = torch.Generator().manual_seed(args.seed)
for j in range(3):
    idx = torch.randperm(L * H, generator=g)[: args.k_main].tolist()
    vecs[f"random{j}"] = fv.build(means["prog:pooled"], [(i // H, i % H) for i in idx])

# injection layer: chosen on the valid split of the vector's own task (pooled: valid of all four)
own_task = {t: (prog_tasks if t == "prog:pooled" else plus_tasks if t == "plus:pooled" else [t.split("@")[0]]) for t in vecs if not t.startswith("random")}
best_layer, sweep = {}, []
for t, srcs in own_task.items():
    va = [i for s in srcs for i in tasks[s]["valid"] if i["ok_full"] and i["corrupted"]]
    res = np.array([fv.predict_layers(i["corrupted"], vecs[t]) for i in va])
    hit = res == np.array([i["tid"] for i in va])[:, None]
    best_layer[t] = int(hit[:, 1:].mean(0).argmax())
    for l in range(L):
        sweep.append({"vector": t, "layer": l, "valid_acc": hit[:, 1 + l].mean(), "base": hit[:, 0].mean()})
    log(f"{t}: valid corrupted {hit[:, 0].mean():.3f} -> best {hit[:, 1:].mean(0).max():.3f} @ layer {best_layer[t]}")
for j in range(3):
    best_layer[f"random{j}"] = best_layer["prog:pooled"]
pd.DataFrame(sweep).to_csv(os.path.join(args.out, "layer_sweep.csv"), index=False)

# ---------- cross-injection (+ alpha sweep) ----------
alphas = [float(a) for a in args.alphas.split(",")]
names = list(vecs)
rows = []
for tgt in prog_tasks + plus_tasks:
    te = [i for i in tasks[tgt]["test"] if i["ok_full"] and i["corrupted"]]
    for a in alphas:
        vl = [None] + [vecs[n] * a for n in names]
        ll = [-1] + [best_layer[n] for n in names]
        hits = np.zeros(len(vl))
        for it in te:
            top, _ = fv.predict_vecs(it["corrupted"], vl, ll)
            hits += np.array(top) == it["tid"]
        for n, h in zip(["none"] + names, hits):
            rows.append({"target": tgt, "vector": n, "alpha": a, "acc": h / len(te), "n": len(te)})
    log(f"cross {tgt}: none={rows[-len(vl)]['acc']:.3f} " + " ".join(
        f"{n}={r['acc']:.2f}" for n, r in zip(["none"] + names, rows[-len(vl):]) if n in ("prog:pooled", tgt, "plus:pooled")))
pd.DataFrame(rows).to_csv(os.path.join(args.out, "cross.csv"), index=False)

# ---------- head overlap and CIE correlation ----------
src = {t: heads[t] for t in heads}
if args.v1 and os.path.exists(os.path.join(args.v1, "summary.json")):
    for r, hs in json.load(open(os.path.join(args.v1, "summary.json")))["heads"].items():
        src[f"v1:{r}"] = [tuple(h) for h in hs]
if args.antonym_cie and os.path.exists(args.antonym_cie):
    a = pd.read_csv(args.antonym_cie).sort_values("cie_mean", ascending=False).head(args.k_main)
    src["antonym"] = list(zip(a.layer.astype(int), a["head"].astype(int)))
    cm["antonym"] = torch.tensor(pd.read_csv(args.antonym_cie).pivot(index="layer", columns="head", values="cie_mean").values).float()
json.dump({"heads": {t: [list(map(int, h)) for h in hs] for t, hs in src.items()}, "best_layer": best_layer,
           "norm": {t: v.norm().item() for t, v in vecs.items()}}, open(os.path.join(args.out, "heads.json"), "w"), indent=1)
ks = list(src)
pd.DataFrame([[len(set(map(tuple, src[x])) & set(map(tuple, src[y]))) / len(set(map(tuple, src[x])) | set(map(tuple, src[y])))
               for y in ks] for x in ks], index=ks, columns=ks).to_csv(os.path.join(args.out, "head_jaccard.csv"))
cks = list(cm)
flat = torch.stack([cm[t].flatten() for t in cks])
pd.DataFrame(np.corrcoef(flat.numpy()), index=cks, columns=cks).to_csv(os.path.join(args.out, "cie_corr.csv"))

# ---------- transplant on dist3|prog ambiguous items ----------
t_alphas = [float(a) for a in args.t_alphas.split(",")]
d3pool = [G.gen_matrix("distribute_three", rng) for _ in range(300)]
trows = []
for K in (0, args.K):
    its = []
    for _ in range(args.n_amb):
        it = G.gen_ambiguous("distribute_three", "progression", rng)
        q = it["matrix"][2]
        it["d"] = q[1] - q[0]
        it["full"] = G.build_prompt(it, rng.sample(d3pool, K), "full", rng)
        it["tid"], it["alt_tid"] = fv.answer_token(it["answer"]), fv.answer_token(it["preds"]["progression"])
        its.append(it)
    for kind in ("prog:d", "prog:d@pooledheads", "prog:pooled", "plus:d", "random0"):
        for a in t_alphas:
            cnt = np.zeros(3)
            for it in its:
                nm = kind.replace(":d", f":{it['d']:+d}")
                v = None if a == 0 else vecs[nm] * a
                top, _ = fv.predict_vecs(it["full"], [v], [best_layer[nm]])
                cnt[0 if top[0] == it["tid"] else 1 if top[0] == it["alt_tid"] else 2] += 1
            trows.append({"K": K, "vector": kind, "alpha": a, "rate_dist3": cnt[0] / len(its), "rate_prog": cnt[1] / len(its),
                          "rate_other": cnt[2] / len(its)})
        log(f"transplant K={K} {kind}: " + " ".join(f"a{r['alpha']:g}:{r['rate_prog']:.2f}" for r in trows[-len(t_alphas):]))
pd.DataFrame(trows).to_csv(os.path.join(args.out, "transplant.csv"), index=False)
torch.save({"vecs": {t: v.cpu() for t, v in vecs.items()}, "best_layer": best_layer, "heads": heads},
           os.path.join(args.out, "vecs.pt"))
log("done")
