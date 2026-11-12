"""Behavioural accuracy of the model on the three prompt types (+ zero-context leakage index).

For every rule and every number of solved example matrices K in --shots:
  full       answer correct with intact context
  corrupted  answer correct after shuffling the context rows' third cells
  zero       answer correct from the query row alone (leakage index)
Ambiguous items (query row consistent with a second rule): share answering the context rule
vs the alternative rule, with full and with zero context.
Writes behavior.csv (one row per rule x K x condition) and prints a table.
"""
import argparse
import json
import os
import random

import pandas as pd

import rpm_gen as G
from fvlib import FV

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--shots", default="0,1,2,4")
p.add_argument("--n", type=int, default=200, help="test items per rule")
p.add_argument("--n_amb", type=int, default=100, help="ambiguous items per pair")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

fv = FV(args.model)
rng = random.Random(args.seed)
rules = G.RULES + ["copy"]
pool = {r: [G.gen_matrix(r, rng) if r != "copy" else G.gen_copy_item(rng)["matrix"] for _ in range(300)] for r in rules}
items = {r: [G.gen_item(r, rng) if r != "copy" else G.gen_copy_item(rng) for _ in range(args.n)] for r in rules}
amb = {pr: [G.gen_ambiguous(*pr, rng) for _ in range(args.n_amb)] for pr in G.PAIRS}


def top1_digit(prompt):
    t = fv.logits(prompt).argmax(-1).item()
    return fv.digit_ids.index(t) if t in fv.digit_ids else None


rows = []
for K in [int(k) for k in args.shots.split(",")]:
    for r in rules:
        for variant in ("full", "corrupted", "zero"):
            if variant == "zero" and K > 0:
                continue                      # zero context does not depend on K
            n_ok = n_tot = n_dig = 0
            for it in items[r]:
                shots = rng.sample(pool[r], K)
                pr = G.build_prompt(it, shots, variant, rng)
                if pr is None:
                    continue
                d = top1_digit(pr)
                n_tot += 1
                n_dig += d is not None
                n_ok += d == it["answer"]
            rows.append({"K": K, "rule": r, "condition": variant, "acc": n_ok / n_tot, "digit_rate": n_dig / n_tot, "n": n_tot})
            print(f"K={K} {r:17s} {variant:9s} acc={n_ok / n_tot:.3f} n={n_tot}", flush=True)
    for (r, a), its in amb.items():
        for variant in ("full", "zero"):
            if variant == "zero" and K > 0:
                continue
            c = {"rule": 0, "alt": 0, "other": 0}
            for it in its:
                pr = G.build_prompt(it, rng.sample(pool[r], K), variant, rng)
                d = top1_digit(pr)
                c["rule" if d == it["answer"] else "alt" if d == it["preds"][a] else "other"] += 1
            n = len(its)
            rows.append({"K": K, "rule": f"{r}|{a}", "condition": f"ambiguous_{variant}",
                         "acc": c["rule"] / n, "alt_rate": c["alt"] / n, "other_rate": c["other"] / n, "n": n})
            print(f"K={K} amb {r}|{a} {variant}: rule={c['rule'] / n:.2f} alt={c['alt'] / n:.2f}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(args.out, "behavior.csv"), index=False)
json.dump(vars(args), open(os.path.join(args.out, "behavior_args.json"), "w"), indent=1)
print(df.pivot_table(index="rule", columns=["condition", "K"], values="acc").round(2).to_string())
