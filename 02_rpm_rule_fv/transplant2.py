"""Rule transplant on Webb Fig. 2d items (dist3 context, query row also a progression), per item.

Contexts: corrupted (K=2, labels shuffled: the A-1 demo, "grey out the context, then plug in a rule"),
full K=0, full K=2. Interventions at the final token, each over a grid of alpha:
  add_prog     + alpha * v_prog,d            (d-matched progression FV, from prog_succ)
  add_dist3    + alpha * v_dist3             (from rule_fv v1)
  diff         + alpha * (v_prog,d - v_dist3)
  random       + alpha * random direction with |v_prog,d|
  swap         heads H = top heads of prog,d and dist3: last-token head outputs replaced by
               prog,d mean + alpha * (prog,d mean - dist3 mean)   (alpha=0: plain replacement)
  swap_const   control: same heads H, constant means instead of prog,d (same formula)
  swap_rand    control: |H| random heads, prog,d means (same formula)
Saves per-item P(dist3 answer), P(progression answer) and top-1, so that demo items and the overall
following rate come from the same file.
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
p.add_argument("--v1", required=True, help="rule_fv run dir (fv_state.pt)")
p.add_argument("--v2", required=True, help="prog_succ run dir (vecs.pt)")
p.add_argument("--K", type=int, default=2)
p.add_argument("--seed", type=int, default=3)
p.add_argument("--n", type=int, default=100)
p.add_argument("--n_mean", type=int, default=100)
p.add_argument("--alphas", default="0,0.5,1,2,3,4,6")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)
t0 = time.time()


def log(m):
    line = f"[{time.time() - t0:7.1f}s] {m}"
    print(line, flush=True)
    open(os.path.join(args.out, "log.txt"), "a").write(line + "\n")


fv = FV(args.model)
L, H, D = fv.L, fv.H, fv.D
rng = random.Random(args.seed)
torch.manual_seed(args.seed)
DS = [-2, -1, 1, 2]
s1 = torch.load(os.path.join(args.v1, "fv_state.pt"))
s2 = torch.load(os.path.join(args.v2, "vecs.pt"))
v_d3, L_d3 = s1["vecs"]["distribute_three"].to(fv.dev), s1["best_layer"]["distribute_three"]
mean_d3, heads_d3 = s1["means"]["distribute_three"], [tuple(h) for h in s1["heads"]["distribute_three"]]
mean_const = s1["means"]["constant"]
v_pr = {d: s2["vecs"][f"prog:{d:+d}"].to(fv.dev) for d in DS}
L_pr = {d: s2["best_layer"][f"prog:{d:+d}"] for d in DS}
heads_pr = {d: [tuple(h) for h in s2["heads"][f"prog:{d:+d}"]] for d in DS}


# ---------- progression means per d (d-consistent prompts, as in prog_succ) ----------
def prog_matrix(d):
    while True:
        m = G.gen_matrix("progression", rng)
        if m[0][1] - m[0][0] == d:
            return m


mean_pr = {}
for d in DS:
    prompts = []
    while len(prompts) < args.n_mean:
        it = G.make_item("progression", prog_matrix(d))
        if it is None:
            continue
        pr = G.build_prompt(it, [prog_matrix(d) for _ in range(args.K)], "full", rng)
        if fv.logits(pr).argmax(-1).item() == fv.answer_token(it["answer"]):
            prompts.append(pr)
    mean_pr[d] = fv.head_means(prompts)
log("progression means done")

# ---------- multi-layer head replacement hook ----------
swap = {"vals": None}          # {layer: [(head, tensor[D])]}, applied to every batch element


def pre_hook(l):
    def fn(module, inp):
        if swap["vals"] is None or l not in swap["vals"]:
            return
        x = inp[0].clone()
        for h, v in swap["vals"][l]:
            x[:, -1, h * D:(h + 1) * D] = v.to(x.device, x.dtype)
        return (x,)
    return fn


for l in range(L):
    fv.layers[l].self_attn.o_proj.register_forward_pre_hook(pre_hook(l))

# ---------- items ----------
d3pool = [G.gen_matrix("distribute_three", rng) for _ in range(300)]
items = []
while len(items) < args.n:
    it = G.gen_ambiguous("distribute_three", "progression", rng)
    q = it["matrix"][2]
    it["d"] = q[1] - q[0]
    shots = rng.sample(d3pool, args.K)
    it["ctx"] = {"corrupted": G.build_prompt(it, shots, "corrupted", rng),
                 "full_K0": G.build_prompt(it, [], "full", rng),
                 f"full_K{args.K}": G.build_prompt(it, shots, "full", rng)}
    if it["ctx"]["corrupted"] is None:
        continue
    it["a_d3"], it["a_pr"] = it["answer"], it["preds"]["progression"]
    items.append(it)

alphas = [float(a) for a in args.alphas.split(",")]
rows = []
for n, it in enumerate(items):
    d = it["d"]
    hs = sorted(set(heads_pr[d]) | set(heads_d3))
    rnd = torch.randn(fv.hidden, generator=torch.Generator().manual_seed(n)).to(fv.dev)
    rnd = rnd / rnd.norm() * v_pr[d].norm()
    for ctx, prompt in it["ctx"].items():
        vl, ll, tags = [None], [-1], [("none", 0.0)]
        for a in alphas:
            if a == 0:
                continue
            for nm, v, lay in (("add_prog", v_pr[d], L_pr[d]), ("add_dist3", v_d3, L_d3),
                               ("diff", v_pr[d] - v_d3, L_pr[d]), ("random", rnd, L_pr[d])):
                vl.append(v * a), ll.append(lay), tags.append((nm, a))
        top, probs = fv.predict_vecs(prompt, vl, ll)
        for (nm, a), t, pr in zip(tags, top, probs):
            rows.append({"item": n, "d": d, "context": ctx, "intervention": nm, "alpha": a,
                         "p_dist3": pr[it["a_d3"]].item(), "p_prog": pr[it["a_pr"]].item(),
                         "top": fv.tok.decode([t]).strip(), "a_dist3": it["a_d3"], "a_prog": it["a_pr"]})
        rh = torch.randperm(L * H, generator=torch.Generator().manual_seed(10_000 + n))[: len(hs)].tolist()
        rh = [(i // H, i % H) for i in rh]
        for nm, heads_, src in (("swap", hs, mean_pr[d]), ("swap_const", hs, mean_const), ("swap_rand", rh, mean_pr[d])):
            for a in alphas:
                swap["vals"] = {}
                for (l, h) in heads_:
                    val = src[l, h] + a * (src[l, h] - mean_d3[l, h])
                    swap["vals"].setdefault(l, []).append((h, val.to(fv.dev)))
                lg = fv.logits(prompt)
                swap["vals"] = None
                pr = torch.softmax(lg, -1)[0, fv.digit_ids].cpu()
                rows.append({"item": n, "d": d, "context": ctx, "intervention": nm, "alpha": a,
                             "p_dist3": pr[it["a_d3"]].item(), "p_prog": pr[it["a_pr"]].item(),
                             "top": fv.tok.decode([lg.argmax(-1).item()]).strip(), "a_dist3": it["a_d3"], "a_prog": it["a_pr"]})
    if n % 20 == 19:
        log(f"{n + 1} items")
df = pd.DataFrame(rows)
df["follow"] = np.where(df.top == df.a_prog.astype(str), "prog", np.where(df.top == df.a_dist3.astype(str), "dist3", "other"))
df.to_csv(os.path.join(args.out, "transplant_items.csv"), index=False)
summ = df.groupby(["context", "intervention", "alpha"]).agg(
    rate_prog=("follow", lambda s: (s == "prog").mean()), rate_dist3=("follow", lambda s: (s == "dist3").mean()),
    p_prog=("p_prog", "mean"), p_dist3=("p_dist3", "mean"), n=("item", "count")).reset_index()
summ.to_csv(os.path.join(args.out, "transplant_summary.csv"), index=False)
for ctx in summ.context.unique():
    g = summ[summ.context == ctx]
    log(f"{ctx}: " + " | ".join(f"{iv} " + " ".join(f"{r.alpha:g}:{r.rate_prog:.2f}/{r.rate_dist3:.2f}"
                                                   for r in g[g.intervention == iv].itertuples()) for iv in g.intervention.unique()))
json.dump({"items": [{k: it[k] for k in ("matrix", "d", "a_d3", "a_pr", "ctx")} for it in items]},
          open(os.path.join(args.out, "items.json"), "w"), indent=1)
log("done")
