"""R5 (11/12 follow-up of E-A): ablate the heads used by the transplant (top-10 heads of prog,d united with the top-10
heads of dist3; 14-18 heads) on the 100 ambiguous items of transplant2.py (items.json of the original run).
Contexts: full K=2, full K=0, corrupted. Last-token replacement of these heads by
  mean  their mean output on shuffled-label dist3 prompts (--n_mean fresh prompts, K=2)
  zero  zeros
  rcor0 / rcor1  their actual output on one shuffled-label dist3 prompt (two donors per item)
Control: --n_rand random head sets with the same number of heads in the same layers (mean, zero, rcor0).
Per item and condition: log P of the ten digits and which answer leads (dist3 / progression / other).
"""
import argparse
import json
import os
import random

import numpy as np
import pandas as pd
import torch

from fu_common import DS, FV, BatchSwap, G, K, Log, digit_lp, lp_cols, shots_for

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--v1", required=True)
p.add_argument("--v2", required=True)
p.add_argument("--t2", required=True)
p.add_argument("--seed", type=int, default=5000)
p.add_argument("--n_mean", type=int, default=100)
p.add_argument("--n_donor", type=int, default=16)
p.add_argument("--n_rand", type=int, default=5)
args = p.parse_args()
log = Log(args.out)
fv = FV(args.model)
sw = BatchSwap(fv)
L, H = fv.L, fv.H
rng = random.Random(args.seed)
s1 = torch.load(os.path.join(args.v1, "fv_state.pt"))
s2 = torch.load(os.path.join(args.v2, "vecs.pt"))
heads_d3 = [tuple(h) for h in s1["heads"]["distribute_three"]]
heads_pr = {d: [tuple(h) for h in s2["heads"][f"prog:{d:+d}"]] for d in DS}
items = json.load(open(os.path.join(args.t2, "items.json")))["items"]

# mean and donors: shuffled-label dist3 prompts (the model solves the intact version)
cors = []
while len(cors) < args.n_mean:
    it = G.gen_item("distribute_three", rng)
    shots = shots_for(it, lambda: G.gen_matrix("distribute_three", rng), K)
    full, cor = G.build_prompt(it, shots, "full", rng), G.build_prompt(it, shots, "corrupted", rng)
    if cor is not None and fv.logits(full).argmax(-1).item() == fv.answer_token(it["answer"]):
        cors.append(cor)
mean = fv.head_means(cors)
donors = [fv.head_means([c]) for c in cors[: args.n_donor]]
zero = torch.zeros_like(mean)
log(f"mean over {len(cors)} shuffled-label dist3 prompts, {len(donors)} donors")

rows = []
for n, it in enumerate(items):
    d = it["d"]
    hs = sorted(set(heads_pr[d]) | set(heads_d3))
    g = torch.Generator().manual_seed(50_000 + n)
    rands = []
    for _ in range(args.n_rand):
        pick, taken = [], set(hs)
        for l, _h in hs:
            for l2 in sorted(range(L), key=lambda x: (abs(x - l), x)):
                free = [h for h in range(H) if (l2, h) not in taken]
                if free:
                    break
            h2 = free[torch.randint(len(free), (1,), generator=g).item()]
            taken.add((l2, h2))
            pick.append((l2, h2))
        rands.append(pick)
    d0, d1 = n % len(donors), (n + 7) % len(donors)
    names, conds = ["none"], [[]]
    for gname, heads_ in [("fv", hs)] + [(f"rand{j}", r) for j, r in enumerate(rands)]:
        for v, src in (("mean", mean), ("zero", zero), ("rcor0", donors[d0])) + ((("rcor1", donors[d1]),) if gname == "fv" else ()):
            names.append(f"{gname}|{v}"), conds.append([(l, h, src[l, h]) for l, h in heads_])
    plan = BatchSwap.compile(conds)
    for ctx, prompt in it["ctx"].items():
        lp, _, top = digit_lp(fv, prompt, len(names), swap=sw, plan=plan)
        for nm, x, t in zip(names, lp, top):
            s = fv.tok.decode([t]).strip()
            rows.append({"item": n, "d": d, "context": ctx, "cond": nm, "n_heads": len(hs), "a_dist3": it["a_d3"], "a_prog": it["a_pr"], "top": s,
                         "follow": "prog" if s == str(it["a_pr"]) else "dist3" if s == str(it["a_d3"]) else "other", **lp_cols(x)})
    if n % 25 == 24:
        log(f"{n + 1} items")
df = pd.DataFrame(rows)
df.to_csv(os.path.join(args.out, "items.csv.gz"), index=False, compression="gzip")
summ = df.groupby(["context", "cond"]).agg(dist3=("follow", lambda s: (s == "dist3").mean()), prog=("follow", lambda s: (s == "prog").mean()),
                                           other=("follow", lambda s: (s == "other").mean())).reset_index()
summ.to_csv(os.path.join(args.out, "summary.csv"), index=False)
json.dump({"args": vars(args), "model": os.path.basename(args.model.rstrip("/")), "n_heads": sorted(set(int(x) for x in df.n_heads)),
           "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "elapsed_s": __import__("time").time() - log.t0}, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
for ctx in ("full_K2", "full_K0", "corrupted"):
    g_ = summ[summ.context == ctx].set_index("cond")
    log(f"{ctx}: " + " | ".join(f"{c} d3={g_.loc[c, 'dist3']:.2f} pr={g_.loc[c, 'prog']:.2f}" for c in ["none", "fv|mean", "fv|zero", "fv|rcor0", "rand0|mean"]))
log("done")
