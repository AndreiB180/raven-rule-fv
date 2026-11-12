"""Phase 2: task vectors per (rule, attribute) and the cross-attribute transfer matrix.

usage: python attr_fv.py --model <path> --out <dir> [--cie exact|atp] [--also_atp] [--fmt named] [--mode simple]
Steps (same method as 02_rpm_rule_fv/rule_fv.py and prog_succ.py, on rpm_attr items):
  E1 behaviour      full / corrupted / zero accuracy on held-out test items (plus multi-rule test items)
  E2 extraction     per task: mean head outputs on full prompts of train items the model solves; per-head CIE on
                    corrupted valid prompts (exact, or attribution patching); vector = top-k heads; injection layer
                    chosen on other corrupted valid prompts (the vector's own task only)
  E3 transfer       every vector injected (at its own layer, alpha 1 and 3) into the corrupted test prompts of every
                    task; per item and condition log P of the 17 answer candidates (10 digits + 7 shape words) and the
                    top-1 token (with the answer cell's and the left cell's values, for the slot-leak analysis). Extra conditions: loo (mean of the same rule's vectors from the OTHER attributes, at the
                    mean of their layers), and controls at the target task's layer: 3 random head sets (target's head
                    means), a random direction with the norm of the target's own vector, the mean of all task vectors
  E3b (--swap_fmt)  the size / color tasks again on test items with size and color swapped inside the cell: does a
                    vector follow the attribute name or the slot position?
  E5 geometry       cosine similarity of the task vectors, head overlap, CIE-map correlation, and the share of the
                    vectors' variance explained by a rule factor vs an attribute factor (additive least squares)
Outputs: config.json, behavior.csv, fv_state.pt, layer_sweep.csv, items.csv.gz, geometry_*.csv, summary.json, log.txt
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch

from attr_common import (A, FV, answer_col, answer_id, cand_ids, cie_fast, cie_whole_layers, layer_sweep, logprobs_vecs,
                         logprobs_vecs_slow, shape_ids, top1_batch)

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--fmt", default="named")
p.add_argument("--mode", default="simple")
p.add_argument("--K", type=int, default=2)
p.add_argument("--tasks", default=",".join(A.default_tasks(with_d2=False)))
p.add_argument("--n_train", type=int, default=200)
p.add_argument("--n_valid", type=int, default=120)
p.add_argument("--n_test", type=int, default=200)
p.add_argument("--n_multi_test", type=int, default=100)
p.add_argument("--n_mean", type=int, default=100)
p.add_argument("--n_cie", type=int, default=40)
p.add_argument("--n_layer", type=int, default=60)
p.add_argument("--k", type=int, default=10)
p.add_argument("--cie", default="exact", choices=["exact", "atp"])
p.add_argument("--also_atp", action="store_true", help="with --cie exact: also compute AtP and correlate the maps")
p.add_argument("--min_acc", type=float, default=0.3)
p.add_argument("--alphas", default="1,3")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--swap_fmt", default="", help="also run E3 for the size / color tasks on test items written in this format "
               "(named_cs: size and color swapped in the cell), every vector at its own layer")
# 11/10 review follow-ups
p.add_argument("--state_from", default="", help="fv_state.pt of an earlier run of the same model and data")
p.add_argument("--reuse", default="", choices=["", "cie", "vectors"],
               help="cie: take head means and CIE maps from --state_from, choose top --k heads and the layer again; "
                    "vectors: take the vectors, heads and layers as they are (frozen) and skip extraction")
p.add_argument("--no_cue_test", action="store_true", help="test prompts (simple, multi, swapped) use shots without cue rows")
p.add_argument("--skip_selfcheck", action="store_true")
args = p.parse_args()
if bool(args.state_from) != bool(args.reuse):
    raise SystemExit("--state_from and --reuse go together")
os.makedirs(args.out, exist_ok=True)
t0 = time.time()


def log(m):
    line = f"[{time.time() - t0:7.1f}s] {m}"
    print(line, flush=True)
    open(os.path.join(args.out, "log.txt"), "a").write(line + "\n")


TASKS = args.tasks.split(",")
fv = FV(args.model)
L, H = fv.L, fv.H
SIDS = shape_ids(fv)
CANDS = cand_ids(fv)
torch.manual_seed(args.seed)

# ---------- data ----------
data = {}
for t in TASKS:
    data[t], _ = A.build_task_data(t, n=(("train", args.n_train), ("valid", args.n_valid), ("test", args.n_test)),
                                   mode=args.mode, K=args.K, fmt=args.fmt, seed=args.seed, n_multi_test=args.n_multi_test,
                                   no_cue_test=args.no_cue_test)
    for sp in data[t].values():
        for it in sp:
            it["tid"] = answer_id(fv, it, SIDS)
json.dump({"args": vars(args), "shapes": A.SHAPES, "cands": CANDS,
           "example": {t: {v: data[t]["test"][0][v] for v in ("full", "corrupted", "zero", "answer_tok")} for t in TASKS}},
          open(os.path.join(args.out, "config.json"), "w"), indent=1)
log(f"data: {len(TASKS)} tasks, fmt={args.fmt}, mode={args.mode}, K={args.K}")

# ---------- self-check: prefix-cache interventions == fvlib's full-prompt versions ----------
# In bf16 the two computations differ by bf16 noise (diag_prefix.py on 3B, 11/09: both are equally far from a float32
# reference; per-prompt exact CIE has r ~ 0.5 against float32 in either path). The method itself is checked in float32:
# parameters cast to float32 (the bf16 weights round-trip exactly), both paths compared, parameters cast back.
it0 = next(i for i in data[TASKS[0]]["valid"] if i["corrupted"] is not None)
m0 = fv.head_means([i["full"] for i in data[TASKS[0]]["train"][:20]])
gck = torch.Generator().manual_seed(5)
v0 = fv.build(m0, [(i // H, i % H) for i in torch.randperm(L * H, generator=gck)[:10].tolist()])
tv, tl = [None, v0, v0 * 3, v0], [-1, L // 3, L // 2, L - 3]
nbytes = sum(p_.numel() for p_ in fv.model.parameters()) * 2
if args.skip_selfcheck:
    log("self-check skipped (--skip_selfcheck)")
elif torch.cuda.mem_get_info(fv.dev)[0] > 1.2 * nbytes:
    for p_ in fv.model.parameters():
        p_.data = p_.data.float()
    a1, _ = logprobs_vecs(fv, it0["corrupted"], tv, tl, CANDS)
    a2, _ = logprobs_vecs_slow(fv, it0["corrupted"], tv, tl, CANDS)
    dl = float(np.abs(a1 - a2).max())
    dc = 0.0
    if args.cie == "exact":                          # whole-prompt reference on 4 layers (all layers is slow in float32)
        lays = sorted({L // 4, L // 2, 3 * L // 4, L - 1})
        c1 = cie_fast(fv, [it0["corrupted"]], [it0["tid"]], m0)[0][lays]
        c2 = cie_whole_layers(fv, it0["corrupted"], it0["tid"], m0, lays)[lays]
        dc = float((c1 - c2).abs().max())
    for p_ in fv.model.parameters():
        p_.data = p_.data.to(torch.bfloat16)
    torch.cuda.empty_cache()
    log(f"self-check in float32 (prefix cache vs whole prompt): logprobs max |diff| {dl:.2e} nats"
        + (f", exact CIE max |diff| {dc:.2e} (layers {lays})" if args.cie == "exact" else ""))
    if dl > 1e-2 or dc > 1e-3:
        raise SystemExit("prefix-cache interventions differ from the whole-prompt computation in float32")
else:
    log("self-check skipped: not enough free GPU memory for a float32 copy (prefix cache checked on 3B by diag_prefix.py)")
assert next(fv.model.parameters()).dtype == torch.bfloat16

# ---------- E1 behaviour ----------
beh = []
for t in TASKS:
    for s, its in data[t].items():
        top = top1_batch(fv, [it["full"] for it in its])
        for it, x in zip(its, top):
            it["ok_full"] = x == it["tid"]
        if s.startswith("test"):
            ci = [it for it in its if it["corrupted"] is not None]
            for it, x in zip(ci, top1_batch(fv, [it["corrupted"] for it in ci])):
                it["ok_cor"] = x == it["tid"]
            for it, x in zip(its, top1_batch(fv, [it["zero"] for it in its])):
                it["ok_zero"] = x == it["tid"]
    for s in ("train", "valid", "test", "test_multi"):
        its = data[t].get(s, [])
        if not its:
            continue
        r = {"task": t, "split": s, "n": len(its), "full": float(np.mean([i["ok_full"] for i in its]))}
        if s.startswith("test"):
            r["corrupted"] = float(np.mean([i["ok_cor"] for i in its if i["corrupted"] is not None]))
            r["zero"] = float(np.mean([i["ok_zero"] for i in its]))
        beh.append(r)
    b = {r["split"]: r for r in beh if r["task"] == t}
    log(f"behaviour {t}: valid full={b['valid']['full']:.2f} test full={b['test']['full']:.2f} "
        f"corrupted={b['test']['corrupted']:.2f} zero={b['test']['zero']:.2f}"
        + (f" | multi full={b['test_multi']['full']:.2f} corrupted={b['test_multi']['corrupted']:.2f}" if "test_multi" in b else ""))
pd.DataFrame(beh).to_csv(os.path.join(args.out, "behavior.csv"), index=False)

# ---------- E2 extraction ----------
means, cies, atps, vecs, heads, best_layer, sweep, extracted = {}, {}, {}, {}, {}, {}, [], []
cie_fn = (lambda p_, t_, m_: cie_fast(fv, p_, t_, m_)) if args.cie == "exact" else fv.cie_atp
ST = torch.load(args.state_from) if args.state_from else None
if args.reuse == "vectors":                            # frozen vectors, heads, layers from the earlier run
    for t in TASKS:
        if t in ST["vecs"]:
            means[t], cies[t] = ST["means"][t], ST["cies"][t]
            vecs[t], heads[t], best_layer[t] = ST["vecs"][t].to(fv.dev), ST["heads"][t], ST["best_layer"][t]
            extracted.append(t)
    log(f"reuse vectors from {args.state_from}: {extracted}")
for t in (TASKS if args.reuse != "vectors" else []):
    vacc = np.mean([i["ok_full"] for i in data[t]["valid"]])
    va = [i for i in data[t]["valid"] if i["ok_full"] and i["corrupted"] is not None]
    tr = [i for i in data[t]["train"] if i["ok_full"]][: args.n_mean]
    if vacc < args.min_acc or len(va) < 10 or len(tr) < 10:
        log(f"skip {t}: valid full acc {vacc:.2f}, {len(va)} usable valid, {len(tr)} train")
        continue
    # CIE prompts and layer-choice prompts are disjoint when there are enough valid items
    cie_its = va[: args.n_cie]
    lay_its = va[args.n_cie: args.n_cie + args.n_layer] if len(va) >= args.n_cie + 20 else va[: args.n_layer]
    if args.reuse == "cie":                            # head means and CIE maps of the earlier run, new k and layer
        means[t], cies[t] = ST["means"][t], ST["cies"][t]
    else:
        means[t] = fv.head_means([i["full"] for i in tr])
        cies[t] = cie_fn([i["corrupted"] for i in cie_its], [i["tid"] for i in cie_its], means[t])
    if args.also_atp and args.cie == "exact":
        atps[t] = fv.cie_atp([i["corrupted"] for i in cie_its], [i["tid"] for i in cie_its], means[t])
    cm = cies[t].mean(0)
    heads[t] = fv.top_heads(cm, args.k)
    vecs[t] = fv.build(means[t], heads[t])
    hits, base = layer_sweep(fv, [(i["corrupted"], i["tid"]) for i in lay_its], vecs[t])
    best_layer[t] = int(hits.argmax())
    for l in range(L):
        sweep.append({"task": t, "layer": l, "acc": hits[l], "base": base, "n": len(lay_its)})
    extracted.append(t)
    extra = ""
    if t in atps:
        r = np.corrcoef(cm.flatten().numpy(), atps[t].mean(0).flatten().numpy())[0, 1]
        ov = len(set(heads[t]) & set(fv.top_heads(atps[t].mean(0), args.k))) / args.k
        extra = f" | AtP vs exact r={r:.2f}, top-{args.k} overlap {ov:.1f}"
    log(f"extract {t}: n_mean={len(tr)} n_cie={len(cie_its)} n_layer={len(lay_its)} | layer-choice acc {base:.2f} -> "
        f"{hits.max():.2f} @ layer {best_layer[t]} | norm {vecs[t].norm():.1f}{extra}")
src_sweep = os.path.join(os.path.dirname(args.state_from), "layer_sweep.csv") if args.state_from else ""
if args.reuse == "vectors" and os.path.exists(src_sweep):   # frozen vectors: keep the earlier run's layer choice (gate)
    import shutil
    shutil.copy(src_sweep, os.path.join(args.out, "layer_sweep.csv"))
else:
    pd.DataFrame(sweep).to_csv(os.path.join(args.out, "layer_sweep.csv"), index=False)
torch.save({"means": means, "cies": cies, "atps": atps, "vecs": {t: v.cpu() for t, v in vecs.items()}, "heads": heads,
            "best_layer": best_layer}, os.path.join(args.out, "fv_state.pt"))
if extracted:
    np.savez(os.path.join(args.out, "vecs.npz"), names=np.array(extracted),
             V=np.stack([vecs[t].float().cpu().numpy() for t in extracted]), layer=np.array([best_layer[t] for t in extracted]))

# ---------- E3 transfer matrix ----------
def rule_key(t):
    r, a, d = A.parse_task(t)
    return (r, d)


conds_base = [("none", None, -1)] + [(f"fv:{s}", vecs[s], best_layer[s]) for s in extracted]
mean_all = torch.stack([vecs[s] for s in extracted]).mean(0) if extracted else None
g = torch.Generator().manual_seed(args.seed)
rand_heads = {t: [[(i // H, i % H) for i in torch.randperm(L * H, generator=g)[: args.k].tolist()] for _ in range(3)]
              for t in extracted}
alphas = [float(a) for a in args.alphas.split(",")]
rows = []
for t in extracted:
    tl = best_layer[t]
    conds = list(conds_base)
    srcs = [s for s in extracted if s != t and rule_key(s) == rule_key(t) and A.parse_task(s)[1] != A.parse_task(t)[1]]
    if srcs:
        conds.append((f"loo:{t}", torch.stack([vecs[s] for s in srcs]).mean(0), int(round(np.mean([best_layer[s] for s in srcs])))))
    for j, hs in enumerate(rand_heads[t]):
        conds.append((f"random{j}", fv.build(means[t], hs), tl))
    gr = torch.Generator().manual_seed(1000 + TASKS.index(t))
    rd = torch.randn(fv.hidden, generator=gr)
    conds.append(("randdir", (rd / rd.norm() * vecs[t].norm().cpu()).to(fv.dev), tl))
    conds.append(("mean_all", mean_all, tl))
    names = [c[0] for c in conds]
    vl_all, ll_all, al_all, nm_all = [], [], [], []
    for a in alphas:
        for nm, v, l in conds:
            if nm == "none" and a != alphas[0]:
                continue
            vl_all.append(None if v is None else v * a)
            ll_all.append(l)
            al_all.append(0.0 if v is None else a)
            nm_all.append(nm)
    for split in ("test", "test_multi"):
        its = [i for i in data[t].get(split, []) if i["corrupted"] is not None]
        for n, it in enumerate(its):
            lp, top = logprobs_vecs(fv, it["corrupted"], vl_all, ll_all, CANDS)
            # values of the answer cell and of the cell to its left, as candidate columns (digit v -> v, shape s -> 10+s),
            # so that outputs copying another slot or the left cell can be counted (slot-leak analysis)
            cell = {f"ans_{a}": (10 + it["m"][a][2][2] if a == "shape" else it["m"][a][2][2]) for a in A.ATTRS}
            cell.update({f"left_{a}": (10 + it["m"][a][2][1] if a == "shape" else it["m"][a][2][1]) for a in A.ATTRS})
            ft = A.item_features(it)
            cell.update({"n_cue": ft["n_cue"], "has_lookup": ft["has_lookup"]})
            for nm, a, l, x, tp in zip(nm_all, al_all, ll_all, lp, top):
                rows.append({"target": t, "split": split, "item": n, "cond": nm, "alpha": a, "layer": l,
                             "ans_col": answer_col(it), "tmat": it["tmat"], "full_correct": bool(it["ok_full"]),
                             "correct": tp == it["tid"], "top_is_cand": tp in CANDS, "top": int(tp),
                             "top_col": CANDS.index(tp) if tp in CANDS else -1, **cell,
                             **{f"lp{j}": float(x[j]) for j in range(len(CANDS))}})
        sub = [r for r in rows if r["target"] == t and r["split"] == split and r["full_correct"]]
        if sub:
            acc = pd.DataFrame(sub).groupby(["cond", "alpha"]).correct.mean()
            log(f"E3 {t} [{split}] n={len({r['item'] for r in sub})}: none={acc.get(('none', 0.0), np.nan):.2f} "
                f"own a1={acc.get((f'fv:{t}', 1.0), np.nan):.2f} a3={acc.get((f'fv:{t}', 3.0), np.nan):.2f} "
                + (f"loo a1={acc.get((f'loo:{t}', 1.0), np.nan):.2f} a3={acc.get((f'loo:{t}', 3.0), np.nan):.2f} " if srcs else "")
                + f"random a1={np.mean([acc.get((f'random{j}', 1.0), np.nan) for j in range(3)]):.2f}")
# ---------- E3b: swapped attribute order (slot position vs attribute name) ----------
if args.swap_fmt:
    for t in extracted:
        if A.parse_task(t)[1] == "shape":
            continue
        sd, _ = A.build_task_data(t, n=(("test", args.n_test),), mode=args.mode, K=args.K, fmt=args.swap_fmt, seed=args.seed,
                                  no_cue_test=args.no_cue_test)
        its = [i for i in sd["test"] if i["corrupted"] is not None]
        for i in its:
            i["tid"] = answer_id(fv, i, SIDS)
        for i, x in zip(its, top1_batch(fv, [i["full"] for i in its])):
            i["ok_full"] = x == i["tid"]
        gr = torch.Generator().manual_seed(2000 + TASKS.index(t))
        rd = torch.randn(fv.hidden, generator=gr)
        conds = [("none", None, -1)] + [(f"fv:{s_}", vecs[s_], best_layer[s_]) for s_ in extracted] + \
                [("randdir", (rd / rd.norm() * vecs[t].norm().cpu()).to(fv.dev), best_layer[t])]
        vl_all, ll_all, al_all, nm_all = [], [], [], []
        for a in alphas:
            for nm, v, l in conds:
                if nm == "none" and a != alphas[0]:
                    continue
                vl_all.append(None if v is None else v * a)
                ll_all.append(l)
                al_all.append(0.0 if v is None else a)
                nm_all.append(nm)
        for n, it in enumerate(its):
            lp, top = logprobs_vecs(fv, it["corrupted"], vl_all, ll_all, CANDS)
            cell = {f"ans_{a}": (10 + it["m"][a][2][2] if a == "shape" else it["m"][a][2][2]) for a in A.ATTRS}
            cell.update({f"left_{a}": (10 + it["m"][a][2][1] if a == "shape" else it["m"][a][2][1]) for a in A.ATTRS})
            ft = A.item_features(it)
            cell.update({"n_cue": ft["n_cue"], "has_lookup": ft["has_lookup"]})
            for nm, a, l, x, tp in zip(nm_all, al_all, ll_all, lp, top):
                rows.append({"target": t, "split": "test_swap", "item": n, "cond": nm, "alpha": a, "layer": l,
                             "ans_col": answer_col(it), "tmat": it["tmat"], "full_correct": bool(it["ok_full"]),
                             "correct": tp == it["tid"], "top_is_cand": tp in CANDS, "top": int(tp),
                             "top_col": CANDS.index(tp) if tp in CANDS else -1, **cell,
                             **{f"lp{j}": float(x[j]) for j in range(len(CANDS))}})
        sub = pd.DataFrame([r for r in rows if r["target"] == t and r["split"] == "test_swap" and r["full_correct"]])
        if len(sub):
            acc = sub.groupby(["cond", "alpha"]).correct.mean()
            other = [s_ for s_ in extracted if A.parse_task(s_)[0] == A.parse_task(t)[0] and A.parse_task(s_)[2] == A.parse_task(t)[2]
                     and A.parse_task(s_)[1] not in (A.parse_task(t)[1], "shape")]
            log(f"E3b {t} [{args.swap_fmt}] full acc {np.mean([i['ok_full'] for i in its]):.2f}, n={sub.item.nunique()}: "
                f"none={acc.get(('none', 0.0), np.nan):.2f} same-name a1={acc.get((f'fv:{t}', 1.0), np.nan):.2f} "
                + " ".join(f"same-slot {o} a1={acc.get((f'fv:{o}', 1.0), np.nan):.2f}" for o in other))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(args.out, "items.csv.gz"), index=False, compression="gzip")

# ---------- E5 geometry ----------
if len(extracted) >= 2:
    V = torch.stack([vecs[s].float().cpu() for s in extracted])
    U = V / V.norm(dim=1, keepdim=True)
    pd.DataFrame((U @ U.T).numpy(), index=extracted, columns=extracted).to_csv(os.path.join(args.out, "geometry_cosine.csv"))
    hj = [[len(set(heads[a]) & set(heads[b])) / len(set(heads[a]) | set(heads[b])) for b in extracted] for a in extracted]
    pd.DataFrame(hj, index=extracted, columns=extracted).to_csv(os.path.join(args.out, "geometry_head_jaccard.csv"))
    C = np.stack([cies[s].mean(0).flatten().numpy() for s in extracted])
    pd.DataFrame(np.corrcoef(C), index=extracted, columns=extracted).to_csv(os.path.join(args.out, "geometry_cie_corr.csv"))
    # additive decomposition v = mu + rule + attribute + residual (least squares on dummy codes), raw and unit vectors
    dec = []
    rk = [f"{r}{'' if d is None else f'{d:+d}'}" for r, _, d in map(A.parse_task, extracted)]
    ak = [A.parse_task(s)[1] for s in extracted]
    R_, A_ = sorted(set(rk)), sorted(set(ak))
    X = np.zeros((len(extracted), 1 + len(R_) + len(A_)))
    X[:, 0] = 1
    for i, (r, a) in enumerate(zip(rk, ak)):
        X[i, 1 + R_.index(r)] = 1
        X[i, 1 + len(R_) + A_.index(a)] = 1
    for kind, M in (("raw", V.numpy()), ("unit", U.numpy())):
        Mc = M - M.mean(0, keepdims=True)
        tot = (Mc ** 2).sum()

        def ss(cols):
            Xs = X[:, cols]
            B, *_ = np.linalg.lstsq(Xs, M, rcond=None)
            return ((Xs @ B - M.mean(0, keepdims=True)) ** 2).sum()
        ir = [0] + list(range(1, 1 + len(R_)))
        ia = [0] + list(range(1 + len(R_), X.shape[1]))
        full_ss = ss(list(range(X.shape[1])))
        dec.append({"vectors": kind, "n_tasks": len(extracted), "share_rule_only": ss(ir) / tot, "share_attr_only": ss(ia) / tot,
                    "share_rule_plus_attr": full_ss / tot, "share_residual": 1 - full_ss / tot,
                    "unique_rule": (full_ss - ss(ia)) / tot, "unique_attr": (full_ss - ss(ir)) / tot})
    pd.DataFrame(dec).to_csv(os.path.join(args.out, "geometry_decomposition.csv"), index=False)
    log("geometry: " + " | ".join(f"{d['vectors']}: rule {d['share_rule_only']:.2f}, attr {d['share_attr_only']:.2f}, "
                                  f"both {d['share_rule_plus_attr']:.2f}" for d in dec))
json.dump({"extracted": extracted, "best_layer": best_layer, "heads": {t: [list(map(int, h)) for h in hs] for t, hs in heads.items()},
           "norm": {t: float(v.norm()) for t, v in vecs.items()}, "L": L, "H": H,
           "gpu": torch.cuda.get_device_name(0), "elapsed_s": time.time() - t0},
          open(os.path.join(args.out, "summary.json"), "w"), indent=1)
log("done")
