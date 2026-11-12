"""Rule-specific function vectors for RPM row rules (pilot v1).

Per rule (constant, progression, distribute_three, arithmetic, plus the copy control task):
  1. mean head outputs on full-context prompts the model answers correctly (train split)
  2. CIE on corrupted prompts (labels of context rows shuffled; valid split)
  3. FV = top-k heads; injection layer chosen on valid corrupted prompts
  4. test: recovery on corrupted prompts, with controls (random heads, mean of rule FVs, copy FV,
     antonym FV from 01), and with the FV injected into zero-context prompts
  5. specificity matrix: FV of rule k injected into corrupted prompts of rule r (answer = r's)
  6. ambiguous items (query row consistent with the context rule r and an alternative a):
     corrupted context: which rule's answer each FV pulls out
     full context ("transplant"): does injecting v_a at strength alpha flip the answer to a's?
Also a shared-head variant: one head set (top-k of the CIE averaged over the four rules), with
rule-specific mean outputs, so that specificity can only come from what the heads carry.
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
p.add_argument("--out", required=True)
p.add_argument("--K", type=int, default=2, help="solved example matrices before the query matrix")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--n_train", type=int, default=200)
p.add_argument("--n_valid", type=int, default=120)
p.add_argument("--n_test", type=int, default=200)
p.add_argument("--n_amb", type=int, default=100)
p.add_argument("--n_mean", type=int, default=100)
p.add_argument("--n_cie", type=int, default=50)
p.add_argument("--ks", default="5,10,20")
p.add_argument("--k_main", type=int, default=10)
p.add_argument("--alphas", default="0,0.5,1,2,3")
p.add_argument("--min_acc", type=float, default=0.5, help="skip FV extraction if full-context valid acc is below this")
p.add_argument("--antonym_fv", default="")
p.add_argument("--cie", default="exact", choices=["exact", "atp"], help="atp: attribution-patching estimate (32B)")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
t0 = time.time()


def log(m):
    line = f"[{time.time() - t0:7.1f}s] {m}"
    print(line, flush=True)
    open(os.path.join(args.out, "log.txt"), "a").write(line + "\n")


fv = FV(args.model)
L = fv.L
rng = random.Random(args.seed)
torch.manual_seed(args.seed)
RULES = G.RULES
ALL = RULES + ["copy"]


def new_item(r):
    return G.gen_copy_item(rng) if r == "copy" else G.gen_item(r, rng)


def shot_matrix(r):
    return G.gen_copy_item(rng)["matrix"] if r == "copy" else G.gen_matrix(r, rng)


pool = {r: [shot_matrix(r) for _ in range(300)] for r in ALL}


def with_prompts(it):
    shots = rng.sample(pool[it["rule"]], args.K)
    it = dict(it)
    for v in ("full", "corrupted", "zero"):
        it[v] = G.build_prompt(it, shots, v, rng)
    it["tid"] = fv.answer_token(it["answer"])
    return it


data = {r: {s: [with_prompts(new_item(r)) for _ in range(n)]
            for s, n in (("train", args.n_train), ("valid", args.n_valid), ("test", args.n_test))} for r in ALL}
amb = {pr: [with_prompts(G.gen_ambiguous(*pr, rng)) for _ in range(args.n_amb)] for pr in G.PAIRS}
json.dump({"args": vars(args), "example": {r: data[r]["test"][0] for r in ALL}}, open(os.path.join(args.out, "config.json"), "w"),
          indent=1, default=str)


def top1(prompt):
    return fv.logits(prompt).argmax(-1).item()


# ---------- 1. behaviour + filters ----------
beh = []
for r in ALL:
    for s in ("train", "valid", "test"):
        for it in data[r][s]:
            it["ok_full"] = top1(it["full"]) == it["tid"]
            if s == "test":
                it["ok_cor"] = it["corrupted"] is not None and top1(it["corrupted"]) == it["tid"]
                it["ok_zero"] = top1(it["zero"]) == it["tid"]
    te = data[r]["test"]
    row = {"rule": r, "full": np.mean([i["ok_full"] for i in te]),
           "corrupted": np.mean([i["ok_cor"] for i in te if i["corrupted"] is not None]),
           "zero": np.mean([i["ok_zero"] for i in te]),
           "valid_full": np.mean([i["ok_full"] for i in data[r]["valid"]])}
    beh.append(row)
    log(f"behaviour {r}: full={row['full']:.3f} corrupted={row['corrupted']:.3f} zero={row['zero']:.3f}")
for pr, its in amb.items():
    for it in its:
        alt_tid = fv.answer_token(it["preds"][it["alt"]])
        it["alt_tid"] = alt_tid
        t = top1(it["full"])
        it["full_pick"] = "rule" if t == it["tid"] else "alt" if t == alt_tid else "other"
    beh.append({"rule": f"{pr[0]}|{pr[1]}", "full": np.mean([i["full_pick"] == "rule" for i in its]),
                "full_alt": np.mean([i["full_pick"] == "alt" for i in its])})
pd.DataFrame(beh).to_csv(os.path.join(args.out, "behavior.csv"), index=False)

# ---------- 2-3. FV extraction per rule ----------
ks = [int(k) for k in args.ks.split(",")]
means, cies, vecs, best_layer, heads, sweep = {}, {}, {}, {}, {}, []
extracted = []
for r in ALL:
    vacc = np.mean([i["ok_full"] for i in data[r]["valid"]])
    if vacc < args.min_acc:
        log(f"skip {r}: valid full-context acc {vacc:.2f} < {args.min_acc}")
        continue
    tr = [i for i in data[r]["train"] if i["ok_full"]][: args.n_mean]
    va = [i for i in data[r]["valid"] if i["ok_full"] and i["corrupted"] is not None]
    means[r] = fv.head_means([i["full"] for i in tr])
    c = (fv.cie if args.cie == "exact" else fv.cie_atp)([i["corrupted"] for i in va[: args.n_cie]], [i["tid"] for i in va[: args.n_cie]], means[r])
    cies[r] = c
    cm = c.mean(0)
    pd.DataFrame([(l, h, cm[l, h].item(), c[:, l, h].std().item()) for l in range(L) for h in range(fv.H)],
                 columns=["layer", "head", "cie_mean", "cie_std"]).to_csv(os.path.join(args.out, f"cie_{r}.csv"), index=False)
    for k in ks:
        hk = fv.top_heads(cm, k)
        v = fv.build(means[r], hk)
        res = np.array([fv.predict_layers(i["corrupted"], v) for i in va])
        hit = res == np.array([i["tid"] for i in va])[:, None]
        for l in range(L):
            sweep.append({"rule": r, "k": k, "layer": l, "valid_acc": hit[:, 1 + l].mean(), "base": hit[:, 0].mean()})
        if k == args.k_main:
            best_layer[r] = int(hit[:, 1:].mean(0).argmax())
            vecs[r], heads[r] = v, hk
        log(f"{r} k={k}: valid corrupted {hit[:, 0].mean():.3f} -> best {hit[:, 1:].mean(0).max():.3f} @ layer {int(hit[:, 1:].mean(0).argmax())}")
    extracted.append(r)
pd.DataFrame(sweep).to_csv(os.path.join(args.out, "layer_sweep.csv"), index=False)
torch.save({"means": means, "cies": cies, "vecs": {r: v.cpu() for r, v in vecs.items()}, "heads": heads,
            "best_layer": best_layer}, os.path.join(args.out, "fv_state.pt"))

rules_x = [r for r in RULES if r in extracted]
# shared-head variant
if rules_x:
    shared_cie = torch.stack([cies[r].mean(0) for r in rules_x]).mean(0)
    shared_heads = fv.top_heads(shared_cie, args.k_main)
    vecs_shared = {r: fv.build(means[r], shared_heads) for r in rules_x}
else:
    shared_heads, vecs_shared = [], {}

# controls
ctrl = {}
if rules_x:
    ctrl["mean_of_rules"] = torch.stack([vecs[r] for r in rules_x]).mean(0)
if "copy" in vecs:
    ctrl["copy"] = vecs["copy"]
if args.antonym_fv and os.path.exists(args.antonym_fv):
    ctrl["antonym"] = torch.load(args.antonym_fv).to(fv.dev)
g = torch.Generator().manual_seed(args.seed)
rand_heads = {}
for r in rules_x:
    picks = []
    for _ in range(3):
        idx = torch.randperm(L * fv.H, generator=g)[: args.k_main].tolist()
        picks.append([(i // fv.H, i % fv.H) for i in idx])
    rand_heads[r] = picks


def layer_of(name, target_rule):
    """Injection layer: the FV's own best layer; controls use the target rule's best layer."""
    return best_layer.get(name, best_layer.get(target_rule, L // 2))


# ---------- 4-5. test: recovery, controls, specificity ----------
rec_rows, spec_rows = [], []
for r in rules_x:
    te = [i for i in data[r]["test"] if i["ok_full"] and i["corrupted"] is not None]
    names, vlist, layers = ["none"], [None], [-1]
    for k in rules_x + (["copy"] if "copy" in vecs else []):
        names.append(f"fv:{k}"), vlist.append(vecs[k]), layers.append(best_layer[k])
    for k in rules_x:
        names.append(f"shared:{k}"), vlist.append(vecs_shared[k]), layers.append(best_layer[r])
    for nm, v in ctrl.items():
        names.append(f"ctrl:{nm}"), vlist.append(v), layers.append(layer_of(nm, r))
    for j, hs in enumerate(rand_heads[r]):
        names.append(f"ctrl:random{j}"), vlist.append(fv.build(means[r], hs)), layers.append(best_layer[r])
    hits = {n: [] for n in names}
    for it in te:
        top, _ = fv.predict_vecs(it["corrupted"], vlist, layers)
        for n, t in zip(names, top):
            hits[n].append(t == it["tid"])
    zero_hits = {"none": [], f"fv:{r}": []}
    for it in te:
        top, _ = fv.predict_vecs(it["zero"], [None, vecs[r]], [-1, best_layer[r]])
        zero_hits["none"].append(top[0] == it["tid"])
        zero_hits[f"fv:{r}"].append(top[1] == it["tid"])
    for n in names:
        rec_rows.append({"target_rule": r, "vector": n, "context": "corrupted", "acc": np.mean(hits[n]), "n": len(te)})
    for n, h in zero_hits.items():
        rec_rows.append({"target_rule": r, "vector": n, "context": "zero", "acc": np.mean(h), "n": len(te)})
    log(f"test {r}: corrupted none={np.mean(hits['none']):.3f} own={np.mean(hits[f'fv:{r}']):.3f} "
        f"random={np.mean([np.mean(hits[f'ctrl:random{j}']) for j in range(3)]):.3f} | zero none={np.mean(zero_hits['none']):.3f} own={np.mean(zero_hits[f'fv:{r}']):.3f}")
pd.DataFrame(rec_rows).to_csv(os.path.join(args.out, "recovery.csv"), index=False)

# ---------- 6. ambiguous items ----------
amb_rows, dose_rows = [], []
alphas = [float(a) for a in args.alphas.split(",")]
for (r, a), its in amb.items():
    usable = [k for k in (r, a) if k in vecs]
    cands = [("none", None, -1)] + [(f"fv:{k}", vecs[k], best_layer[k]) for k in rules_x] + \
            [(f"ctrl:{n}", v, layer_of(n, r)) for n, v in ctrl.items()]
    for ctxv in ("corrupted", "full"):
        cnt = {n: {"rule": 0, "alt": 0, "other": 0} for n, _, _ in cands}
        m = 0
        for it in its:
            if it[ctxv] is None:
                continue
            m += 1
            top, _ = fv.predict_vecs(it[ctxv], [c[1] for c in cands], [c[2] for c in cands])
            for (n, _, _), t in zip(cands, top):
                cnt[n]["rule" if t == it["tid"] else "alt" if t == it["alt_tid"] else "other"] += 1
        for n in cnt:
            amb_rows.append({"pair": f"{r}|{a}", "context_rule": r, "alt_rule": a, "context": ctxv, "vector": n,
                             "rate_rule": cnt[n]["rule"] / m, "rate_alt": cnt[n]["alt"] / m, "rate_other": cnt[n]["other"] / m, "n": m})
    # dose-response on full context: scale v_alt, v_rule, and a random direction with v_alt's norm
    if a in vecs:
        torch.manual_seed(0)
        rnd = torch.randn(fv.hidden, device=fv.dev)
        rnd = rnd / rnd.norm() * vecs[a].norm()
        for nm, base, lay in (("alt", vecs[a], best_layer[a]), ("rule", vecs.get(r), best_layer.get(r)), ("random", rnd, best_layer[a])):
            if base is None:
                continue
            vl = [None if al == 0 else base * al for al in alphas]
            ll = [-1 if al == 0 else lay for al in alphas]
            acc = np.zeros((len(alphas), 3))
            pa = np.zeros(len(alphas))
            for it in its:
                top, probs = fv.predict_vecs(it["full"], vl, ll)
                for j, t in enumerate(top):
                    acc[j, 0 if t == it["tid"] else 1 if t == it["alt_tid"] else 2] += 1
                pa += probs[:, it["preds"][a]].numpy()
            for j, al in enumerate(alphas):
                dose_rows.append({"pair": f"{r}|{a}", "injected": nm, "alpha": al, "rate_rule": acc[j, 0] / len(its),
                                  "rate_alt": acc[j, 1] / len(its), "rate_other": acc[j, 2] / len(its), "p_alt_mean": pa[j] / len(its)})
    log(f"ambiguous {r}|{a} done")
pd.DataFrame(amb_rows).to_csv(os.path.join(args.out, "ambiguous.csv"), index=False)
pd.DataFrame(dose_rows).to_csv(os.path.join(args.out, "transplant_dose.csv"), index=False)

# ---------- head overlap ----------
def jac(a, b):
    a, b = set(map(tuple, a)), set(map(tuple, b))
    return len(a & b) / len(a | b)


ov = [{"a": x, "b": y, "jaccard_top10": jac(heads[x], heads[y])} for x in heads for y in heads]
pd.DataFrame(ov).to_csv(os.path.join(args.out, "head_overlap.csv"), index=False)
json.dump({"heads": {r: [list(map(int, h)) for h in hs] for r, hs in heads.items()},
           "shared_heads": [list(map(int, h)) for h in shared_heads], "best_layer": best_layer,
           "fv_norm": {r: v.norm().item() for r, v in vecs.items()}, "extracted": extracted,
           "gpu": torch.cuda.get_device_name(0), "elapsed_s": time.time() - t0},
          open(os.path.join(args.out, "summary.json"), "w"), indent=1)
log("done")
