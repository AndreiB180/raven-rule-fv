"""Rule-VoE (demo A-7): per-cell surprisal of the completed matrix, and how a rule intervention moves it.

For the transplant2 items (Webb Fig. 2d, intact context, K=2) the query matrix is completed two ways:
with the distribute-three answer a and with the progression answer a+3d.
  context cells   surprisal -log2 P(digit | prefix) from one clean forward pass of the completed text
  final cell      surprisal under each intervention, taken from transplant2's per-item probabilities
                  (none; head swap -> progression means, alpha=0.5; + v_dist3, alpha=2)
Outputs voe.json (all items) and figs/voe_demo.png (one item, RAVEN style, cells coloured by surprisal),
figs/voe_stats.png (final-cell surprisal over all items).
usage: python rule_voe.py --model <path> --t2 <v2_transplant dir>
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import matplotlib as mpl
from matplotlib import cm
from matplotlib.colors import Normalize

from fvlib import FV
from render_raven import NOTE, render

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--t2", required=True)
p.add_argument("--ctx", default="full_K2")
p.add_argument("--swap_alpha", type=float, default=0.5)
p.add_argument("--d3_alpha", type=float, default=2.0)
p.add_argument("--tag", default="", help="suffix for the output files, e.g. _a2")
args = p.parse_args()
fd = os.path.join(args.t2, "figs")
os.makedirs(fd, exist_ok=True)
MODEL = os.path.basename(args.model.rstrip("/"))

fv = FV(args.model)
items = json.load(open(os.path.join(args.t2, "items.json")))["items"]
df = pd.read_csv(os.path.join(args.t2, "transplant_items.csv"))
df = df[df.context == args.ctx]
ivs = {"none": ("none", 0.0), "swap_prog": ("swap", args.swap_alpha), "add_dist3": ("add_dist3", args.d3_alpha)}


@torch.no_grad()
def cell_surprisal(text):
    """-log2 P of every digit token given its prefix (digits are single tokens)."""
    ids = fv.ids(text)
    lp = torch.log_softmax(fv.model(input_ids=ids).logits[0].float(), -1)
    toks = ids[0].tolist()
    out = []
    for t in range(1, len(toks)):
        if toks[t] in fv.digit_ids:
            out.append(-lp[t - 1, toks[t]].item() / np.log(2))
    return out


res = []
for n, it in enumerate(items):
    prompt = it["ctx"][args.ctx]
    row = {"item": n, "d": it["d"], "a_dist3": it["a_d3"], "a_prog": it["a_pr"], "cells": {}, "final": {}}
    for comp, ans in (("dist3", it["a_d3"]), ("prog", it["a_pr"])):
        s = cell_surprisal(prompt + f"{ans}]")
        row["cells"][comp] = s[-9:]                       # query matrix, row-major, last = the answer cell
        for name, (iv, a) in ivs.items():
            r = df[(df.item == n) & (df.intervention == iv) & (df.alpha == a)].iloc[0]
            row["final"].setdefault(name, {})[comp] = -np.log2(max(r[f"p_{comp}"], 1e-12))
    res.append(row)
json.dump({"args": vars(args), "items": res}, open(os.path.join(args.t2, f"voe{args.tag}.json"), "w"), indent=1)

# ---------- stats over items ----------
S = {name: {c: np.array([r["final"][name][c] for r in res]) for c in ("dist3", "prog")} for name in ivs}
fig, ax = plt.subplots(figsize=(5.6, 3.3))
x = np.arange(len(ivs))
for k, (c, col) in enumerate((("dist3", "#55A868"), ("prog", "#DD8452"))):
    m = [np.median(S[nm][c]) for nm in ivs]
    q1 = [np.percentile(S[nm][c], 25) for nm in ivs]
    q3 = [np.percentile(S[nm][c], 75) for nm in ivs]
    ax.bar(x + (k - .5) * .36, m, .36, color=col, yerr=[np.subtract(m, q1), np.subtract(q3, m)], capsize=2,
           label=f"last cell filled with the {c} answer")
fr = {nm: np.mean(S[nm]["prog"] > S[nm]["dist3"]) for nm in ivs}
labs = ["no intervention", f"head swap → prog (α={args.swap_alpha:g})", f"+ v_dist3 (α={args.d3_alpha:g})"]
ax.set_xticks(x, [f"{l}\nprog fill more surprising\nin {fr[nm]:.0%} of items" for l, nm in zip(labs, ivs)], fontsize=6.5)
ax.set_ylabel("surprisal of the last cell (bits)\nmedian, IQR")
ax.legend(fontsize=6, loc="upper right")
ax.set_title(f"Rule-VoE on Webb Fig. 2d items, intact context ({MODEL}, n={len(res)})", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(fd, f"voe_stats{args.tag}.png"), dpi=170)
plt.close(fig)

# ---------- demo item ----------
demo = json.load(open(os.path.join(fd, "demo_item.json")))["item"] if os.path.exists(os.path.join(fd, "demo_item.json")) else 0
r = res[demo]
m_true = items[demo]["matrix"]
vmax = 8.0
norm, cmap = Normalize(0, vmax), mpl.colormaps["Reds"]
fig, axs = plt.subplots(2, 2, figsize=(6.4, 7.0))
for i, (comp, ans) in enumerate((("dist3", r["a_dist3"]), ("prog", r["a_prog"]))):
    for j, name in enumerate(("none", "swap_prog")):
        cells = list(r["cells"][comp])
        cells[-1] = r["final"][name][comp]
        fills = [[cmap(norm(min(cells[3 * a + b], vmax))) for b in range(3)] for a in range(3)]
        mat = [list(m_true[0]), list(m_true[1]), [m_true[2][0], m_true[2][1], ans]]
        render(mat, None, ax=axs[i, j], fills=fills, complete=True, rule="distribute_three")
        axs[i, j].set_title(f"{'no intervention' if name == 'none' else 'head swap → progression'}\n"
                            f"last cell = {ans}: {cells[-1]:.1f} bits", fontsize=8)
fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs, shrink=.6, label="surprisal (bits)")
fig.suptitle("The vector changes what the model expects, not just what it says", fontsize=9)
fig.text(0.45, 0.01, NOTE + f"; {MODEL}, 2 solved matrices before the query", ha="center", fontsize=6, color="#777", style="italic")
fig.savefig(os.path.join(fd, f"voe_demo{args.tag}.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("demo item", demo, {k: {c: round(v, 2) for c, v in d.items()} for k, d in r["final"].items()})
for nm in ivs:
    print(nm, "median bits dist3 fill", np.median(S[nm]["dist3"]).round(2), "prog fill", np.median(S[nm]["prog"]).round(2),
          "prog more surprising", np.mean(S[nm]["prog"] > S[nm]["dist3"]).round(2))
