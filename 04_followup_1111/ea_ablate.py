"""E-A  Necessity: replace the last-token output of each rule vector's top-k heads on full-context items the model
solves, and measure the damage (accuracy, logit margin of the correct digit) per (ablated head set x item rule).

Items: held-out (query matrix never used in train / valid of rule_fv.py seed 0 or prog_succ.py seed 1), full context K=2.
  targets  constant, distribute_three, copy (rule_fv-style prompts), prog:d (d-consistent prompts as in prog_succ.py)
Head sets: v1 rules constant / progression (mixed d) / distribute_three / copy: top-k of the saved CIE map, k in --ks;
           v2 prog:d and plus:k: the saved top-10 heads (no CIE map was saved, so k=10 only).
Replacement of head (l, h) at the last token, for an item of task T:
  cor   mean output of that head over corrupted (labels shuffled) prompts of task T   -> removes rule information only
  alt   mean output over full prompts of another task (constant for dist3 items, distribute_three for all others)
Control: for every head set, --n_rand random head sets with the same number of heads in the same layers (not in the set;
         when a layer has no free head left, the nearest layer with one).
Means are computed here on fresh prompts (model correct in full context) whose query matrices are not test matrices.
Output: items.csv.gz (one row per item x condition, log P of the ten digits), meta.json, means.pt.
"""
import argparse
import json
import os
import random

import pandas as pd
import torch

from fu_common import ALL, DS, FV, BatchSwap, G, K, Log, digit_lp, heldout_items, key, lp_cols, mstr, prog_matrix, rebuild_v1, rebuild_v2, shots_for

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--v1", required=True)
p.add_argument("--v2", required=True)
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=2000)
p.add_argument("--n_rule", type=int, default=150)
p.add_argument("--n_prog", type=int, default=100)
p.add_argument("--n_mean", type=int, default=100)
p.add_argument("--ks", default="10,20,40")
p.add_argument("--n_rand", type=int, default=5)
args = p.parse_args()
log = Log(args.out)
used1, used2 = rebuild_v1(), rebuild_v2()
fv = FV(args.model)
sw = BatchSwap(fv)
L, H = fv.L, fv.H
rng = random.Random(args.seed)
s1 = torch.load(os.path.join(args.v1, "fv_state.pt"))
s2 = torch.load(os.path.join(args.v2, "vecs.pt"))
ks = [int(k) for k in args.ks.split(",")]

# ---------- head sets ----------
sets = {}
for r in ("constant", "progression", "distribute_three", "copy"):
    if r not in s1["cies"]:
        continue
    cm = s1["cies"][r].mean(0)
    for k in ks:
        sets[f"{r}|k{k}"] = [tuple(h) for h in fv.top_heads(cm, k)]
    assert sets[f"{r}|k10"] == [tuple(h) for h in s1["heads"][r]], f"top-10 heads of {r} differ from the saved ones"
for t in [f"prog:{d:+d}" for d in DS] + [f"plus:{d:+d}" for d in DS]:
    sets[f"{t}|k10"] = [tuple(h) for h in s2["heads"][t]]
g = torch.Generator().manual_seed(args.seed)
rand = {}
for nm, hs in sets.items():
    grp = []
    for _ in range(args.n_rand):
        pick, taken = [], set(hs)
        for l, _h in hs:
            # same layer; if every head of that layer is already used (k=40 on a 16-head model), the nearest layer with a free head
            for l2 in sorted(range(L), key=lambda x: (abs(x - l), x)):
                free = [h for h in range(H) if (l2, h) not in taken]
                if free:
                    break
            h2 = free[torch.randint(len(free), (1,), generator=g).item()]
            taken.add((l2, h2))
            pick.append((l2, h2))
        grp.append(pick)
    rand[nm] = grp
log(f"{len(sets)} head sets, {args.n_rand} same-layer random sets each")

# ---------- tasks ----------
tasks = {}
for r in ("constant", "distribute_three", "copy"):
    new_item = (lambda: G.gen_copy_item(rng)) if r == "copy" else (lambda r=r: G.gen_item(r, rng))
    shot_m = (lambda: G.gen_copy_item(rng)["matrix"]) if r == "copy" else (lambda r=r: G.gen_matrix(r, rng))
    tasks[r] = {"rule": r, "new_item": new_item, "shot_m": shot_m, "excl": used1[r][0], "n": args.n_rule}
for d in DS:
    tasks[f"prog:{d:+d}"] = {"rule": "progression", "new_item": (lambda d=d: G.make_item("progression", prog_matrix(d, rng))),
                             "shot_m": (lambda d=d: prog_matrix(d, rng)), "excl": used2[d][0] | used1["progression"][0], "n": args.n_prog}
ALT = {t: ("constant" if t == "distribute_three" else "distribute_three") for t in tasks}


def prompts(tk, it):
    shots = shots_for(it, tk["shot_m"])
    return G.build_prompt(it, shots, "full", rng), G.build_prompt(dict(it, rule=tk["rule"]), shots, "corrupted", rng)


test, mean_full, mean_cor, meta = {}, {}, {}, {"tasks": {}}
for t, tk in tasks.items():          # test items and their prompts first: they do not depend on the model
    test[t] = heldout_items(tk["new_item"], tk["excl"], tk["n"])
    for it in test[t]:
        it["full"], it["cor"] = prompts(tk, it)
for t, tk in tasks.items():
    tkeys = {key(i["matrix"]) for i in test[t]}
    fulls, cors, tries = [], [], 0
    while len(fulls) < args.n_mean and tries < 20000:
        tries += 1
        it = tk["new_item"]()
        if it is None or key(it["matrix"]) in tkeys:
            continue
        full, cor = prompts(tk, it)
        if cor is None or fv.logits(full).argmax(-1).item() != fv.answer_token(it["answer"]):
            continue
        fulls.append(full), cors.append(cor)
    mean_full[t], mean_cor[t] = fv.head_means(fulls), fv.head_means(cors)
    meta["tasks"][t] = {"n_test": len(test[t]), "n_mean": len(fulls)}
    log(f"task {t}: {len(test[t])} held-out test items, means over {len(fulls)} prompts")
torch.save({"mean_full": mean_full, "mean_cor": mean_cor}, os.path.join(args.out, "means.pt"))

# ---------- conditions (same for every item of a task) ----------
rows = []
for t, tk in tasks.items():
    names, conds = ["clean"], [[]]
    for nm, hs in sets.items():
        for mode, src in (("cor", mean_cor[t]), ("alt", mean_full[ALT[t]])):
            names.append(f"{nm}|{mode}|fv"), conds.append([(l, h, src[l, h]) for l, h in hs])
            for j, rh in enumerate(rand[nm]):
                names.append(f"{nm}|{mode}|rand{j}"), conds.append([(l, h, src[l, h]) for l, h in rh])
    plan = BatchSwap.compile(conds)
    for n, it in enumerate(test[t]):
        full, cor = it["full"], it["cor"]
        lp, isd, _ = digit_lp(fv, full, len(names), swap=sw, plan=plan)
        base = {"task": t, "item": n, "matrix": mstr(it["matrix"]), "answer": it["answer"]}
        for nm, a, b in zip(names, lp, isd):
            rows.append({**base, "cond": nm, **lp_cols(a), "top_is_digit": bool(b)})
        if cor is not None:
            lpc, isc, _ = digit_lp(fv, cor, 1)
            rows.append({**base, "cond": "corrupted_prompt", **lp_cols(lpc[0]), "top_is_digit": bool(isc[0])})
    log(f"task {t}: {len(test[t])} items x {len(names)} conditions done")
pd.DataFrame(rows).to_csv(os.path.join(args.out, "items.csv.gz"), index=False, compression="gzip")
meta.update({"args": vars(args), "model": os.path.basename(args.model.rstrip("/")), "alt": ALT,
             "sets": {k: [list(map(int, h)) for h in v] for k, v in sets.items()},
             "rand": {k: [[list(map(int, h)) for h in s] for s in v] for k, v in rand.items()},
             "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "elapsed_s": log.t0 and (__import__("time").time() - log.t0)})
json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
log(f"done, {len(rows)} rows")
