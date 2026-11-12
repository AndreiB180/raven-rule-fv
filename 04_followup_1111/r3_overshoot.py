"""R3 + R6 (11/12 follow-up of E-C / E-F): step vectors that overshoot, re-run with two correction rules fixed beforehand.

Rules, applied mechanically to every prog:d and plus:k vector of the model (family = the four steps of prog or of plus):
  L  the vector's layer differs from the median layer of the other three by >= 4  ->  move it to the layer within
     median +- 2 where its own validation curve (v2_prog_succ/layer_sweep.csv) is highest (ties: closest to the median,
     then deeper)
  N  the vector's norm exceeds 1.5 x the median norm of the other three  ->  rescale it to that median
Variants: orig, L, N, LN (an untouched vector is the same in all four).
(a) the 100 ambiguous items of transplant2.py (items.json): corrupted and full K=2 context, alpha in --alphas,
    add_plus (k = d), add_prog, rand_plus (random direction with the variant vector's norm, same layer, redrawn per item),
    add_plus_o<k'> for the three wrong steps (same variant treatment).
(b) --f2: held-out re-test in the manner of stats_eval.py's v2 part (new seed): prog:d items and +k items, corrupted,
    alpha 1 and 3, every prog / plus step vector in every variant, and prog:pooled.
(c) --pm2: exploratory, 60 new ambiguous items for d = -2 and for d = +2: v_plus,d at its layer -4..+4, alpha 1..6,
    with its own norm and rescaled to |v_prog,d|; random direction; v_prog,d as reference.
"""
import argparse
import json
import os
import random

import numpy as np
import pandas as pd
import torch

from fu_common import DS, FV, G, K, Log, digit_lp, heldout_items, key, lp_cols, mstr, prog_matrix, rebuild_v1, rebuild_v2, shots_for

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--v1", required=True)
p.add_argument("--v2", required=True)
p.add_argument("--t2", required=True)
p.add_argument("--alphas", default="1,2,3,4")
p.add_argument("--f2", action="store_true")
p.add_argument("--pm2", action="store_true")
p.add_argument("--seed_f2", type=int, default=1100)
p.add_argument("--seed_pm2", type=int, default=3200)
p.add_argument("--n_f2", type=int, default=120)
p.add_argument("--n_pm2", type=int, default=60)
args = p.parse_args()
log = Log(args.out)
s1 = torch.load(os.path.join(args.v1, "fv_state.pt"))
s2 = torch.load(os.path.join(args.v2, "vecs.pt"))
sweep = pd.read_csv(os.path.join(args.v2, "layer_sweep.csv"))
VAR = ["orig", "L", "N", "LN"]

# ---------- the two rules ----------
fix = {}
for fam in ("prog", "plus"):
    names = [f"{fam}:{d:+d}" for d in DS]
    lay = {n: int(s2["best_layer"][n]) for n in names}
    nrm = {n: float(s2["vecs"][n].norm()) for n in names}
    for n in names:
        oth = [m for m in names if m != n]
        med_l, med_n = float(np.median([lay[m] for m in oth])), float(np.median([nrm[m] for m in oth]))
        e = {"layer": lay[n], "norm": nrm[n], "median_layer_others": med_l, "median_norm_others": med_n, "L": None, "N": None}
        if abs(lay[n] - med_l) >= 4:
            sw_ = sweep[(sweep.vector == n) & (sweep.layer >= med_l - 2) & (sweep.layer <= med_l + 2)].copy()
            sw_["dist"] = (sw_.layer - med_l).abs()
            sw_ = sw_.sort_values(["valid_acc", "dist", "layer"], ascending=[False, True, False])
            e["L"] = int(sw_.layer.iloc[0])
            e["L_valid_acc"], e["orig_valid_acc"] = float(sw_.valid_acc.iloc[0]), float(sweep[(sweep.vector == n) & (sweep.layer == lay[n])].valid_acc.iloc[0])
        if nrm[n] > 1.5 * med_n:
            e["N"] = med_n / nrm[n]
        fix[n] = e
        if e["L"] is not None or e["N"] is not None:
            log(f"rule hit {n}: layer {lay[n]} (others' median {med_l}) -> L={e['L']}; norm {nrm[n]:.2f} (others' median {med_n:.2f}) -> N scale={e['N']}")
if not any(e["L"] is not None or e["N"] is not None for e in fix.values()):
    log("no vector is touched by rule L or rule N")

fv = FV(args.model)
L = fv.L


def variant(name, var):
    """(vector, layer) of a step vector under a variant."""
    v, l, e = s2["vecs"][name].to(fv.dev), int(s2["best_layer"][name]), fix[name]
    if "L" in var and e["L"] is not None:
        l = e["L"]
    if "N" in var and e["N"] is not None:
        v = v * e["N"]
    return v, l


alphas = [float(a) for a in args.alphas.split(",")]
meta = {"args": vars(args), "model": os.path.basename(args.model.rstrip("/")), "rules": fix, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}

# ---------- (a) ambiguous items ----------
items = json.load(open(os.path.join(args.t2, "items.json")))["items"]
rows = []
for n, it in enumerate(items):
    d = it["d"]
    tags, vl, ll = [("none", "orig", 0.0)], [None], [-1]
    for var in VAR:
        vp, lp_ = variant(f"plus:{d:+d}", var)
        vg, lg_ = variant(f"prog:{d:+d}", var)
        rnd = torch.randn(fv.hidden, generator=torch.Generator().manual_seed(20_000 + n)).to(fv.dev)
        rnd = rnd / rnd.norm() * vp.norm()
        cand = [("add_plus", vp, lp_), ("add_prog", vg, lg_), ("rand_plus", rnd, lp_)]
        for k in DS:
            if k != d:
                vo, lo = variant(f"plus:{k:+d}", var)
                cand.append((f"add_plus_o{k:+d}", vo, lo))
        for a in alphas:
            for nm, v, l in cand:
                tags.append((nm, var, a)), vl.append(v * a), ll.append(l)
    for ctx in ("corrupted", "full_K2"):
        lp, isd, top = digit_lp(fv, it["ctx"][ctx], len(vl), vl, ll)
        for (nm, var, a), x, b, t in zip(tags, lp, isd, top):
            s = fv.tok.decode([t]).strip()
            rows.append({"item": n, "d": d, "context": ctx, "intervention": nm, "variant": var, "alpha": a, "top": s, "top_is_digit": bool(b),
                         "a_dist3": it["a_d3"], "a_prog": it["a_pr"],
                         "follow": "prog" if s == str(it["a_pr"]) else "dist3" if s == str(it["a_d3"]) else "other", **lp_cols(x)})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(args.out, "items_a.csv.gz"), index=False, compression="gzip")
g = df[(df.context == "corrupted") & (df.alpha == 3) & df.intervention.isin(["add_plus", "add_prog", "rand_plus"])]
log("(a) corrupted, alpha 3, rate of the progression answer: " + " | ".join(
    f"{iv}/{var} {(x.follow == 'prog').mean():.2f}" for (iv, var), x in g.groupby(["intervention", "variant"])))

# ---------- (b) held-out F2-style re-test ----------
if args.f2:
    used1, used2 = rebuild_v1(), rebuild_v2()
    rng = random.Random(args.seed_f2)
    stepv = [f"prog:{d:+d}" for d in DS] + [f"plus:{d:+d}" for d in DS]
    tags, vl, ll = [("none", "orig", 0.0)], [None], [-1]
    for a in (1.0, 3.0):
        tags.append(("prog:pooled", "orig", a)), vl.append(s2["vecs"]["prog:pooled"].to(fv.dev) * a), ll.append(int(s2["best_layer"]["prog:pooled"]))
        for var in VAR:
            for nm in stepv:
                v, l = variant(nm, var)
                tags.append((nm, var, a)), vl.append(v * a), ll.append(l)
    rows = []

    def run(target, n, it, full, cor):
        lpf, df_, _ = digit_lp(fv, full, 1, [None], [-1])
        fc = bool(df_[0] and lpf[0].argmax() == it["answer"])
        lp, isd, _ = digit_lp(fv, cor, len(vl), vl, ll)
        for (nm, var, a), x, b in zip(tags, lp, isd):
            rows.append({"target": target, "item": n, "answer": it["answer"], "matrix": mstr(it["matrix"]), "full_correct": fc, "cond": nm, "variant": var,
                         "alpha": a, **lp_cols(x), "top_is_digit": bool(b)})

    for d in DS:
        test = heldout_items(lambda d=d: G.make_item("progression", prog_matrix(d, rng)), used2[d][0], args.n_f2)
        for n, it in enumerate(test):
            shots = shots_for(it, lambda d=d: prog_matrix(d, rng))
            full, cor = G.build_prompt(it, shots, "full", rng), G.build_prompt(it, shots, "corrupted", rng)
            if cor is not None:
                run(f"prog:{d:+d}", n, it, full, cor)
        log(f"(b) prog:{d:+d}: {len(test)} held-out items")
    for k in DS:
        xs = [x for x in range(G.LO, G.HI + 1) if G.ok(x + k)]
        for n in range(args.n_f2):
            pick = rng.sample(xs, 7)
            rws, q = [[x, x + k] for x in pick[:-1]], pick[-1]
            labs = None
            for _ in range(1000):
                lb = [r_[1] for r_ in rws]
                rng.shuffle(lb)
                if all(x + k != y for (x, _), y in zip(rws, lb)):
                    labs = lb
                    break
            if labs is None:
                continue
            it = {"answer": q + k, "matrix": [[q, q + k]]}
            full = "\n".join(G.fmt_row(r_) for r_ in rws) + f"\n[{q}] ["
            cor = "\n".join(G.fmt_row([x, y]) for (x, _), y in zip(rws, labs)) + f"\n[{q}] ["
            run(f"plus:{k:+d}", n, it, full, cor)
        log(f"(b) plus:{k:+d}: {args.n_f2} items")
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "items_f2.csv.gz"), index=False, compression="gzip")

# ---------- (c) d = +-2 ambiguous items, layer and strength scan of the +k vector (exploratory) ----------
if args.pm2:
    rng = random.Random(args.seed_pm2)
    d3pool = [G.gen_matrix("distribute_three", rng) for _ in range(300)]
    rows = []
    for d in (-2, 2):
        its = []
        while len(its) < args.n_pm2:
            it = G.gen_ambiguous("distribute_three", "progression", rng)
            if it["matrix"][2][1] - it["matrix"][2][0] != d:
                continue
            cor = G.build_prompt(it, rng.sample(d3pool, K), "corrupted", rng)
            if cor is not None:
                its.append((it, cor))
        vp, lp0 = s2["vecs"][f"plus:{d:+d}"].to(fv.dev), int(s2["best_layer"][f"plus:{d:+d}"])
        vg, lg0 = s2["vecs"][f"prog:{d:+d}"].to(fv.dev), int(s2["best_layer"][f"prog:{d:+d}"])
        for n, (it, cor) in enumerate(its):
            rnd = torch.randn(fv.hidden, generator=torch.Generator().manual_seed(70_000 + n)).to(fv.dev)
            rnd = rnd / rnd.norm() * vp.norm()
            tags, vl, ll = [("none", 0, 0.0)], [None], [-1]
            for a in (1.0, 2.0, 3.0, 4.0, 6.0):
                tags.append(("add_prog", 0, a)), vl.append(vg * a), ll.append(lg0)
                for off in range(-4, 5):
                    if 0 <= lp0 + off < L:
                        for nm, v in (("add_plus", vp), ("add_plus_normprog", vp / vp.norm() * vg.norm()), ("rand_plus", rnd)):
                            tags.append((nm, off, a)), vl.append(v * a), ll.append(lp0 + off)
            lp, isd, top = digit_lp(fv, cor, len(vl), vl, ll)
            a_pr, a_d3 = it["preds"]["progression"], it["answer"]
            for (nm, off, a), x, b, t in zip(tags, lp, isd, top):
                s = fv.tok.decode([t]).strip()
                rows.append({"d": d, "item": n, "matrix": mstr(it["matrix"]), "intervention": nm, "offset": off, "alpha": a, "top_is_digit": bool(b),
                             "follow": "prog" if s == str(a_pr) else "dist3" if s == str(a_d3) else "other", **lp_cols(x)})
        log(f"(c) d={d:+d}: {len(its)} items, plus layer {lp0} norm {vp.norm():.1f}, prog layer {lg0} norm {vg.norm():.1f}")
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "items_pm2.csv.gz"), index=False, compression="gzip")
meta["elapsed_s"] = __import__("time").time() - log.t0
json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
log("done")
