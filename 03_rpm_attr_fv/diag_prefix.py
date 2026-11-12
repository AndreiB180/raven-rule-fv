"""Is the prefix-cache shortcut (attr_common.Prefix) as accurate as rerunning the whole prompt? (11/09 diagnostic)

The start-up self-check of attr_fv.py compared the two bf16 computations with each other and found differences of the
order of the CIE values themselves. Here both bf16 paths are compared with a float32 reference (the same weights cast
to float32, whole prompt): if the prefix path's error is no larger than the whole-prompt path's error, the shortcut is
fine and the self-check threshold was too strict for bf16. Also: float32 prefix vs float32 whole prompt (should agree
to ~1e-5, which tests the method itself).
usage: python diag_prefix.py --model <path> --out <dir> [--task dist3@size] [--n 3]
"""
import argparse
import json
import os

import numpy as np
import torch

from attr_common import A, FV, answer_id, cand_ids, cie_fast, logprobs_vecs, logprobs_vecs_slow, shape_ids, top1_batch

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--task", default="dist3@size")
p.add_argument("--n", type=int, default=3)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
fv = FV(args.model)
L, H = fv.L, fv.H
SIDS, CANDS = shape_ids(fv), cand_ids(fv)
data, _ = A.build_task_data(args.task, n=(("train", 60), ("valid", 40)), fmt="named", K=2)
for sp in data.values():
    for it in sp:
        it["tid"] = answer_id(fv, it, SIDS)
tr = [i for i, ok in zip(data["train"], top1_batch(fv, [i["full"] for i in data["train"]])) if ok == i["tid"]][:30]
va = [i for i, ok in zip(data["valid"], top1_batch(fv, [i["full"] for i in data["valid"]])) if ok == i["tid"] and i["corrupted"]][: args.n]
means = fv.head_means([i["full"] for i in tr])
g = torch.Generator().manual_seed(0)
heads = [(i // H, i % H) for i in torch.randperm(L * H, generator=g)[:10].tolist()]
v = fv.build(means, heads)
rd = torch.randn(fv.hidden, generator=g)
vecs = [None, v, v * 3, v, v * 3, (rd / rd.norm() * v.norm().cpu()).to(fv.dev)]
lays = [-1, L // 3, L // 3, 2 * L // 3, 2 * L // 3, L // 2]


def run_all():
    out = {"lp_slow": [], "lp_fast": [], "cie_slow": [], "cie_fast": []}
    for it in va:
        a, _ = logprobs_vecs_slow(fv, it["corrupted"], vecs, lays, CANDS)
        b, _ = logprobs_vecs(fv, it["corrupted"], vecs, lays, CANDS)
        out["lp_slow"].append(a)
        out["lp_fast"].append(b)
        out["cie_slow"].append(fv.cie([it["corrupted"]], [it["tid"]], means)[0].numpy())
        out["cie_fast"].append(cie_fast(fv, [it["corrupted"]], [it["tid"]], means)[0].numpy())
    return {k: np.stack(x) for k, x in out.items()}


bf = run_all()
fv.model.float()                                     # same weights, float32 (hooks unchanged)
fp = run_all()


def cmp(a, b):
    return {"max_abs": float(np.abs(a - b).max()), "mean_abs": float(np.abs(a - b).mean()),
            "r": float(np.corrcoef(a.flatten(), b.flatten())[0, 1])}


res = {"n_prompts": len(va), "vec_norm": float(v.norm()), "cie_fp32_max": float(np.abs(fp["cie_slow"]).max()),
       "cie_fp32_mean_abs": float(np.abs(fp["cie_slow"]).mean()),
       "lp:  bf16 whole vs fp32": cmp(bf["lp_slow"], fp["lp_slow"]), "lp:  bf16 prefix vs fp32": cmp(bf["lp_fast"], fp["lp_slow"]),
       "lp:  fp32 prefix vs fp32 whole": cmp(fp["lp_fast"], fp["lp_slow"]),
       "cie: bf16 whole vs fp32": cmp(bf["cie_slow"], fp["cie_slow"]), "cie: bf16 prefix vs fp32": cmp(bf["cie_fast"], fp["cie_slow"]),
       "cie: fp32 prefix vs fp32 whole": cmp(fp["cie_fast"], fp["cie_slow"]),
       "cie: bf16 prefix vs bf16 whole": cmp(bf["cie_fast"], bf["cie_slow"])}
for k in ("cie_slow", "cie_fast"):          # does the top-10 head set agree with the fp32 reference?
    for src, d in (("bf16", bf), ("fp32", fp)):
        if src == "fp32" and k == "cie_slow":
            continue
        ref = set(np.argsort(fp["cie_slow"].mean(0).flatten())[-10:])
        got = set(np.argsort(d[k].mean(0).flatten())[-10:])
        res[f"top10 overlap with fp32 whole: {src} {k}"] = len(ref & got) / 10
json.dump(res, open(os.path.join(args.out, "diag_prefix.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
