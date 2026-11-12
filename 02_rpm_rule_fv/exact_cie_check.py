"""32B constant: are the AtP-chosen heads the reason k=80 only reaches ~0.63? (11/08)

Rebuilds the exact valid prompts rule_fv.py used for the constant CIE (seed 0, first n_cie valid items the model
answers correctly in full context), computes the exact per-head CIE (fvlib.cie) on them with the same head means,
compares it with the AtP map stored in fv_state.pt, and writes a copy of fv_state.pt whose cies[rule] is the exact
map, so that k_sweep.py can be rerun unchanged on it (python k_sweep.py --v1 <out> --rules constant ...).
usage: python exact_cie_check.py --model <path> --v1 <rule_fv run dir> --out <dir> [--rule constant]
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
p.add_argument("--rule", default="constant")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
t0 = time.time()
cfg = json.load(open(os.path.join(args.v1, "config.json")))["args"]
K, ALL = cfg["K"], G.RULES + ["copy"]
assert ALL.index(args.rule) == 0 or args.rule == "constant", "data rebuild below only covers the first rule"

# same generation order as rule_fv.py: pool for every task, then train / valid / test of the first rule (constant)
rng = random.Random(cfg["seed"])
new_item = lambda r: G.gen_copy_item(rng) if r == "copy" else G.gen_item(r, rng)
shot = lambda r: G.gen_copy_item(rng)["matrix"] if r == "copy" else G.gen_matrix(r, rng)
pool = {r: [shot(r) for _ in range(300)] for r in ALL}
data = {}
for s, n in (("train", cfg["n_train"]), ("valid", cfg["n_valid"])):
    data[s] = []
    for _ in range(n):
        it = new_item(args.rule)
        shots = rng.sample(pool[args.rule], K)
        data[s].append({v: G.build_prompt(it, shots, v, rng) for v in ("full", "corrupted")} | {"answer": it["answer"]})

fv = FV(args.model)
st = torch.load(os.path.join(args.v1, "fv_state.pt"))
va = []
for it in data["valid"]:
    tid = fv.answer_token(it["answer"])
    if it["corrupted"] is not None and fv.logits(it["full"]).argmax(-1).item() == tid:
        va.append((it["corrupted"], tid))
va = va[: cfg["n_cie"]]
print(f"[{time.time() - t0:7.1f}s] {len(va)} valid corrupted prompts", flush=True)
ex = fv.cie([c for c, _ in va], [t for _, t in va], st["means"][args.rule])
em, am = ex.mean(0), st["cies"][args.rule].mean(0)
pd.DataFrame([(l, h, em[l, h].item(), ex[:, l, h].std().item()) for l in range(fv.L) for h in range(fv.H)],
             columns=["layer", "head", "cie_mean", "cie_std"]).to_csv(os.path.join(args.out, f"cie_{args.rule}_exact.csv"), index=False)
row = {"rule": args.rule, "n_cie": len(va), "r_atp_vs_exact": float(np.corrcoef(am.flatten(), em.flatten())[0, 1]),
       "s_per_prompt_exact": (time.time() - t0) / max(len(va), 1)}
for k in (10, 20, 40, 80):
    a, b = set(FV.top_heads(am, k)), set(FV.top_heads(em, k))
    row[f"top{k}_overlap"] = len(a & b) / k
pd.DataFrame([row]).to_csv(os.path.join(args.out, "exact_vs_atp.csv"), index=False)
print(json.dumps(row), flush=True)
st2 = dict(st)
st2["cies"] = dict(st["cies"])
st2["cies"][args.rule] = ex
torch.save(st2, os.path.join(args.out, "fv_state.pt"))
print(f"[{time.time() - t0:7.1f}s] done", flush=True)
