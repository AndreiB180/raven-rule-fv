"""Plots for one or more seed runs: CIE heatmap (layer x head) and zero-shot layer sweep."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

runs = sys.argv[1:-1]
out = sys.argv[-1]
os.makedirs(out, exist_ok=True)

# CIE heatmap, averaged over seeds
cies = [pd.read_csv(os.path.join(r, "cie.csv")) for r in runs]
c = pd.concat(cies).groupby(["layer", "head"]).cie_mean.mean().unstack()
fig, ax = plt.subplots(figsize=(6, 8))
v = np.abs(c.values).max()
im = ax.imshow(c.values, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
ax.set_xlabel("head")
ax.set_ylabel("layer")
ax.set_title(f"Antonym CIE, Qwen2.5-3B (mean of {len(runs)} seeds)")
fig.colorbar(im, ax=ax, label="Δ P(correct first token)")
top = c.stack().sort_values(ascending=False).head(10)
for (l, h), _ in top.items():
    ax.add_patch(plt.Rectangle((h - .5, l - .5), 1, 1, fill=False, ec="k", lw=1.2))
fig.tight_layout()
fig.savefig(os.path.join(out, "cie_heatmap.png"), dpi=160)

# layer sweep, mean ± std over seeds
sw = pd.concat([pd.read_csv(os.path.join(r, "layer_sweep.csv")).assign(seed=i) for i, r in enumerate(runs)])
base = np.mean([json.load(open(os.path.join(r, "summary.json")))["ks"]["10"]["zs_base_test"] for r in runs])
fig, ax = plt.subplots(figsize=(7, 4))
for k, g in sw.groupby("k"):
    m = g.groupby("layer").zs_test.agg(["mean", "std"])
    ax.plot(m.index, m["mean"], label=f"+FV (top {k} heads)")
    ax.fill_between(m.index, m["mean"] - m["std"].fillna(0), m["mean"] + m["std"].fillna(0), alpha=.15)
ax.axhline(base, color="gray", ls="--", label="zero-shot, no FV")
ax.set_xlabel("layer where FV is added")
ax.set_ylabel("zero-shot accuracy (test, ICL-correct queries)")
ax.set_title("Antonym FV on Qwen2.5-3B")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(out, "layer_sweep.png"), dpi=160)

# aggregated table
rows = []
for r in runs:
    s = json.load(open(os.path.join(r, "summary.json")))
    for k, v in s["ks"].items():
        rows.append({"seed": s["seed"], "k": int(k), "best_layer": v["best_layer_on_valid"],
                     "zs_base": v["zs_base_test"], "zs_fv": v["zs_fv_test"],
                     "zs_fv_L/3": v["zs_fv_test_layer_L/3"],
                     "shuf_base": v["shuf_base_test"], "shuf_fv": v["shuf_fv_test"],
                     "zs_base_unf": v.get("zs_base_test_unfiltered"), "zs_fv_unf": v.get("zs_fv_test_unfiltered"),
                     "icl_test": s["icl_acc_test"], "n_test_filtered": s["n_test_filtered"]})
t = pd.DataFrame(rows)
t.to_csv(os.path.join(out, "results_by_seed.csv"), index=False)
agg = t.groupby("k").agg(["mean", "std"]).drop(columns="seed", level=0)
agg.to_csv(os.path.join(out, "results_summary.csv"))
print(agg.round(3).to_string())
