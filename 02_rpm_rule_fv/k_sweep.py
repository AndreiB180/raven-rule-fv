"""How many heads does each rule vector need? Recovery vs k, reusing a rule_fv run's head means and CIE.

For each rule and k: FV from the top-k heads of that run's mean CIE, injection layer chosen on fresh valid
corrupted prompts, accuracy on fresh test corrupted prompts; control: k random heads (same means), at the
FV's layer. Answers whether "constant fades in 32B at k=10" is a head-count effect.
usage: python k_sweep.py --model <path> --v1 <rule_fv run dir> --out <dir>
"""
import argparse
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
p.add_argument("--K", type=int, default=2)
p.add_argument("--ks", default="5,10,20,40,80")
p.add_argument("--rules", default="constant,copy,distribute_three,progression")
p.add_argument("--n_valid", type=int, default=60)
p.add_argument("--n_test", type=int, default=150)
p.add_argument("--seed", type=int, default=7)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
t0 = time.time()
fv = FV(args.model)
L, H = fv.L, fv.H
st = torch.load(os.path.join(args.v1, "fv_state.pt"))
rng = random.Random(args.seed)
g = torch.Generator().manual_seed(args.seed)


def log(m):
    line = f"[{time.time() - t0:7.1f}s] {m}"
    print(line, flush=True)
    open(os.path.join(args.out, "log.txt"), "a").write(line + "\n")


def prompts(r, n):
    out = []
    while len(out) < n:
        it = G.gen_copy_item(rng) if r == "copy" else G.gen_item(r, rng)
        shots = [G.gen_copy_item(rng)["matrix"] if r == "copy" else G.gen_matrix(r, rng) for _ in range(args.K)]
        f, c = G.build_prompt(it, shots, "full", rng), G.build_prompt(it, shots, "corrupted", rng)
        tid = fv.answer_token(it["answer"])
        if c is not None and fv.logits(f).argmax(-1).item() == tid:     # ICL-correct items only, as in rule_fv
            out.append((c, tid))
    return out


rows = []
for r in args.rules.split(","):
    if r not in st["means"]:
        log(f"skip {r}: not extracted in {args.v1}")
        continue
    means, cm = st["means"][r], st["cies"][r].mean(0)
    va, te = prompts(r, args.n_valid), prompts(r, args.n_test)
    base = np.mean([fv.logits(c).argmax(-1).item() == t for c, t in te])
    for k in [int(x) for x in args.ks.split(",")]:
        v = fv.build(means, fv.top_heads(cm, k))
        res = np.array([fv.predict_layers(c, v) for c, _ in va])
        hit = res == np.array([t for _, t in va])[:, None]
        lay = int(hit[:, 1:].mean(0).argmax())
        idx = torch.randperm(L * H, generator=g)[:k].tolist()
        vr = fv.build(means, [(i // H, i % H) for i in idx])
        acc = np.zeros(2)
        for c, t in te:
            top, _ = fv.predict_vecs(c, [v, vr], [lay, lay])
            acc += np.array(top) == t
        acc /= len(te)
        rows.append({"rule": r, "k": k, "layer": lay, "valid_best": hit[:, 1:].mean(0).max(), "test_none": base,
                     "test_fv": acc[0], "test_random": acc[1], "fv_norm": v.norm().item(), "n_test": len(te)})
        log(f"{r} k={k}: layer {lay}, test none={base:.3f} fv={acc[0]:.3f} random={acc[1]:.3f}")
        pd.DataFrame(rows).to_csv(os.path.join(args.out, "k_sweep.csv"), index=False)
log("done")
