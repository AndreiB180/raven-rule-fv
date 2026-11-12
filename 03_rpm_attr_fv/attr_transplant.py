"""Phase 2, E4: rule transplant across attributes on Webb-style ambiguous items (needs attr_fv.py's fv_state.pt).

Items (e4_items.py): the target attribute (size or color) follows distribute_three in the context; its query row is also
a progression step (set {a, a+d, a+2d}, query [a+d, a+2d]): distribute_three answers a, progression with d answers
a+3d (Webb et al. 2023, Fig. 2d). d = +-1 (the progression tasks that have vectors). Other attributes: fixed (simple).
  --design legacy  the 11/09 runs: random draws, train / valid matrices of dist3@<attr> skipped (14 / 9 distinct matrices)
  --design v2      the 11/10 runs: all 24 ambiguous matrices per attribute, d balanced, --per_matrix items each, shots
                   never share the query matrix's row set
Conditions, full context, alpha in --alphas: none; prog<d>@<attr> (same attribute); prog<d>@<other attr> (other
attribute); dist3@<attr>, dist3@<other attr>; random directions with the norm and at the layer of the same-attribute
progression vector and (v2) of the other-attribute one; random heads (dist3@<attr> head means, same-attribute layer).
Output (in --run, or --run/<--out_sub>): transplant.csv (rates) and transplant_items.csv.gz (per item and condition,
with the target matrix and the query row, so matrices can be the statistical unit).
usage: python attr_transplant.py --model <path> --run <attr_fv.py output dir> [--design v2 --out_sub e4v2]
"""
import argparse
import os
import random
import time

import pandas as pd
import torch

from attr_common import A, FV, logprobs_vecs
import e4_items as E

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--run", required=True)
p.add_argument("--n", type=int, default=100, help="legacy: items per attribute")
p.add_argument("--design", default="legacy", choices=["legacy", "v2"])
p.add_argument("--per_matrix", type=int, default=4, help="v2: items per ambiguous matrix")
p.add_argument("--alphas", default="1,2,3,4")
p.add_argument("--K", type=int, default=2)
p.add_argument("--fmt", default="named")
p.add_argument("--seed", type=int, default=7)
p.add_argument("--out_sub", default="")
args = p.parse_args()
t0 = time.time()
out = os.path.join(args.run, args.out_sub) if args.out_sub else args.run
os.makedirs(out, exist_ok=True)


def log(m):
    line = f"[{time.time() - t0:7.1f}s] E4 {m}"
    print(line, flush=True)
    open(os.path.join(out, "log.txt"), "a").write(line + "\n")


fv = FV(args.model)
st = torch.load(os.path.join(args.run, "fv_state.pt"))
vecs, bl = {k: v.to(fv.dev) for k, v in st["vecs"].items()}, st["best_layer"]
rng = random.Random(args.seed)
alphas = [float(a) for a in args.alphas.split(",")]
rows, irows = [], []
log(f"design {args.design}" + (f", {args.per_matrix} items per matrix" if args.design == "v2" else f", n={args.n}"))
for attr in A.NUMERIC:
    other = [a for a in A.NUMERIC if a != attr][0]
    t_d3 = A.task_name("distribute_three", attr)
    if t_d3 not in vecs:
        log(f"skip {attr}: no dist3 vector")
        continue
    if args.design == "legacy":
        items = E.legacy_items(rng, attr, args.n, args.fmt, args.K, vec_tasks=set(vecs))
    else:
        items = E.v2_items(rng, attr, args.per_matrix, args.fmt, args.K)
    log(f"{attr}: {len(items)} items, {len({i['tmat'] for i in items})} matrices, {len({i['qset'] for i in items})} query rows "
        f"(d = +1: {sum(i['d'] == 1 for i in items)}, d = -1: {sum(i['d'] == -1 for i in items)})")
    g = torch.Generator().manual_seed(args.seed)
    H = fv.H
    rh = [(i // H, i % H) for i in torch.randperm(fv.L * H, generator=g)[:10].tolist()]
    vr = fv.build(st["means"][t_d3], rh) if t_d3 in st["means"] else None
    for n_it, it in enumerate(items):
        d = it["d"]
        same, cross = A.task_name("progression", attr, d), A.task_name("progression", other, d)
        conds = [("none", None, -1, 0.0)]
        for a in alphas:
            for nm, key in (("prog same attr", same), ("prog other attr", cross), ("dist3 same attr", t_d3),
                            ("dist3 other attr", A.task_name("distribute_three", other))):
                if key in vecs:
                    conds.append((nm, vecs[key] * a, bl[key], a))
            gr = torch.Generator().manual_seed(len(irows))
            rd = torch.randn(fv.hidden, generator=gr)
            conds.append(("random direction", (rd / rd.norm() * vecs[same].norm().cpu()).to(fv.dev) * a, bl[same], a))
            if args.design == "v2" and cross in vecs:      # matched to the other-attribute vector (norm and layer)
                gr2 = torch.Generator().manual_seed(100000 + len(irows))
                rd2 = torch.randn(fv.hidden, generator=gr2)
                conds.append(("random direction (other attr)", (rd2 / rd2.norm() * vecs[cross].norm().cpu()).to(fv.dev) * a,
                              bl[cross], a))
            if vr is not None:
                conds.append(("random heads", vr * a, bl[same], a))
        lp, top = logprobs_vecs(fv, it["full"], [c[1] for c in conds], [c[2] for c in conds], list(fv.digit_ids))
        for (nm, _, l, a), x, tp in zip(conds, lp, top):
            pick = "dist3" if tp == fv.digit_ids[it["a_d3"]] else "prog" if tp == fv.digit_ids[it["a_pr"]] else "other"
            irows.append({"attr": attr, "item": n_it, "d": d, "tmat": it["tmat"], "qset": it["qset"], "cond": nm, "alpha": a,
                          "layer": l, "pick": pick, "lp_d3": float(x[it["a_d3"]]), "lp_pr": float(x[it["a_pr"]])})
    di = pd.DataFrame([r for r in irows if r["attr"] == attr])
    for (c, a), gg in di.groupby(["cond", "alpha"]):
        vc = gg.pick.value_counts(normalize=True)
        rows.append({"attr": attr, "cond": c, "alpha": a, "n": len(gg), "n_matrices": gg.tmat.nunique(),
                     "rate_dist3": vc.get("dist3", 0.0), "rate_prog": vc.get("prog", 0.0), "rate_other": vc.get("other", 0.0)})
    r = pd.DataFrame([x for x in rows if x["attr"] == attr])
    log(f"{attr}: " + " | ".join(f"{x.cond} a{x.alpha:g} prog={x.rate_prog:.2f}" for x in r.itertuples()
                                 if x.cond in ("none", "prog same attr", "prog other attr", "random direction (other attr)")
                                 and x.alpha in (0.0, 3.0, 4.0)))
pd.DataFrame(rows).to_csv(os.path.join(out, "transplant.csv"), index=False)
pd.DataFrame(irows).to_csv(os.path.join(out, "transplant_items.csv.gz"), index=False, compression="gzip")
log("done")
