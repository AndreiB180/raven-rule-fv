"""Does attribution patching (fvlib.cie_atp) pick the same heads as exact CIE (fvlib.cie)?

Needed for 32B, where exact per-head CIE would take ~18 GPU-hours. For each rule: head means on full
prompts, AtP CIE on corrupted prompts (same recipe as rule_fv.py, fresh items), then compare the mean
AtP map with the exact map saved by rule_fv.py (cie_<rule>.csv of the same model): Pearson r over all
heads, top-10 overlap, and AtP split-half r as a noise ceiling. Optionally (--exact) also run exact CIE
on the same prompts.
usage: python atp_check.py --model <path> --v1 <rule_fv run dir> --out <dir> [--device cpu]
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
p.add_argument("--out", required=True)
p.add_argument("--device", default=None)
p.add_argument("--K", type=int, default=2)
p.add_argument("--n_mean", type=int, default=60)
p.add_argument("--n_cie", type=int, default=40)
p.add_argument("--rules", default="constant,progression,distribute_three,copy")
p.add_argument("--exact", action="store_true")
p.add_argument("--seed", type=int, default=5)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
t0 = time.time()
fv = FV(args.model, args.device)
rng = random.Random(args.seed)


def item(r):
    return G.gen_copy_item(rng) if r == "copy" else G.gen_item(r, rng)


def shot(r):
    return G.gen_copy_item(rng)["matrix"] if r == "copy" else G.gen_matrix(r, rng)


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


rows = []
for r in args.rules.split(","):
    full, cor, tids = [], [], []
    while len(cor) < args.n_cie or len(full) < args.n_mean:
        it = item(r)
        shots = [shot(r) for _ in range(args.K)]
        f = G.build_prompt(it, shots, "full", rng)
        c = G.build_prompt(it, shots, "corrupted", rng)
        tid = fv.answer_token(it["answer"])
        if c is None or fv.logits(f).argmax(-1).item() != tid:
            continue
        if len(full) < args.n_mean:
            full.append(f)
        elif len(cor) < args.n_cie:
            cor.append(c), tids.append(tid)
    means = fv.head_means(full)
    t1 = time.time()
    atp = fv.cie_atp(cor, tids, means)
    t_atp = (time.time() - t1) / len(cor)
    am = atp.mean(0)
    ex = torch.tensor(pd.read_csv(os.path.join(args.v1, f"cie_{r}.csv")).pivot(index="layer", columns="head", values="cie_mean").values).float()
    half = atp.shape[0] // 2
    split = np.corrcoef(atp[:half].mean(0).flatten(), atp[half:].mean(0).flatten())[0, 1]
    top = lambda m: [tuple(x) for x in FV.top_heads(m, 10)]
    row = {"rule": r, "r_atp_vs_exact_v1": float(np.corrcoef(am.flatten(), ex.flatten())[0, 1]),
           "top10_jaccard_vs_exact_v1": jac(top(am), top(ex)), "atp_split_half_r": float(split), "s_per_prompt_atp": t_atp}
    if args.exact:
        t1 = time.time()
        exs = fv.cie(cor, tids, means).mean(0)
        row.update({"r_atp_vs_exact_same": float(np.corrcoef(am.flatten(), exs.flatten())[0, 1]),
                    "top10_jaccard_vs_exact_same": jac(top(am), top(exs)),
                    "r_exact_same_vs_exact_v1": float(np.corrcoef(exs.flatten(), ex.flatten())[0, 1]),
                    "top10_jaccard_exact_same_vs_v1": jac(top(exs), top(ex)),
                    "s_per_prompt_exact": (time.time() - t1) / len(cor)})
    rows.append(row)
    print(f"[{time.time() - t0:7.1f}s] " + json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    pd.DataFrame([(l, h, am[l, h].item()) for l in range(fv.L) for h in range(fv.H)], columns=["layer", "head", "cie_mean"]) \
        .to_csv(os.path.join(args.out, f"atp_{r}.csv"), index=False)
pd.DataFrame(rows).to_csv(os.path.join(args.out, "atp_check.csv"), index=False)
print("done")
