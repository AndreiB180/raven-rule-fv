"""Figures for one rule_fv.py run: python plot_rules.py <run_dir> [antonym_cie.csv]"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

run = sys.argv[1]
ant_cie = sys.argv[2] if len(sys.argv) > 2 else None
fig_dir = os.path.join(run, "figs")
os.makedirs(fig_dir, exist_ok=True)
S = json.load(open(os.path.join(run, "summary.json")))
MODEL = os.path.basename(json.load(open(os.path.join(run, "config.json")))["args"]["model"].rstrip("/"))
rules = S["extracted"]
COL = {"constant": "#4C72B0", "progression": "#DD8452", "distribute_three": "#55A868", "arithmetic": "#C44E52", "copy": "#8172B3"}
SHORT = {"constant": "const", "progression": "prog", "distribute_three": "dist3", "arithmetic": "arith", "copy": "copy"}

# 1. CIE heatmaps
cie = {r: pd.read_csv(os.path.join(run, f"cie_{r}.csv")).pivot(index="layer", columns="head", values="cie_mean") for r in rules}
panels = list(rules) + (["antonym"] if ant_cie else [])
if ant_cie:
    cie["antonym"] = pd.read_csv(ant_cie).pivot(index="layer", columns="head", values="cie_mean")
vmax = max(np.abs(c.values).max() for c in cie.values())
fig, axs = plt.subplots(1, len(panels), figsize=(2.3 * len(panels), 6), sharey=True)
for ax, r in zip(np.atleast_1d(axs), panels):
    c = cie[r]
    im = ax.imshow(c.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    top = c.stack().sort_values(ascending=False).head(10)
    for (l, h), _ in top.items():
        ax.add_patch(plt.Rectangle((h - .5, l - .5), 1, 1, fill=False, ec="k", lw=1))
    ax.set_title(SHORT.get(r, r))
    ax.set_xlabel("head")
np.atleast_1d(axs)[0].set_ylabel("layer")
fig.colorbar(im, ax=axs, shrink=.6, label="CIE (Δ P(answer))")
fig.suptitle(f"Causal indirect effect per head, {MODEL} (boxes: top-10)")
fig.savefig(os.path.join(fig_dir, "cie_heatmaps.png"), dpi=150, bbox_inches="tight")
plt.close(fig)

# 2. layer sweep
sw = pd.read_csv(os.path.join(run, "layer_sweep.csv"))
fig, ax = plt.subplots(figsize=(7, 3.8))
for r in rules:
    g = sw[(sw.rule == r) & (sw.k == 10)]
    ax.plot(g.layer, g.valid_acc, color=COL[r], label=SHORT[r])
    ax.axhline(g.base.iloc[0], color=COL[r], ls=":", lw=1)
ax.set_xlabel("layer where the rule FV is added (top-10 heads)")
ax.set_ylabel("accuracy, corrupted context (valid)")
ax.set_title("Rule FV recovery vs injection layer (dotted: no FV)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(fig_dir, "layer_sweep.png"), dpi=150)
plt.close(fig)

# 3. recovery bars
rec = pd.read_csv(os.path.join(run, "recovery.csv"))
tr = [r for r in rules if r != "copy"]
cats = [("none", "no FV", "#bbbbbb"), ("own", "own rule FV", None), ("shared_own", "own FV, shared heads", "#999999"),
        ("random", "random heads", "#dddddd"), ("ctrl:mean_of_rules", "mean of rule FVs", "#777777"),
        ("ctrl:copy", "copy FV", COL["copy"]), ("ctrl:antonym", "antonym FV", "#222222")]
fig, ax = plt.subplots(figsize=(8, 3.8))
w = 0.8 / len(cats)
for j, (key, lab, c) in enumerate(cats):
    vals = []
    for r in tr:
        g = rec[(rec.target_rule == r) & (rec.context == "corrupted")]
        if key == "own":
            v = g[g.vector == f"fv:{r}"].acc
        elif key == "shared_own":
            v = g[g.vector == f"shared:{r}"].acc
        elif key == "random":
            v = pd.Series([g[g.vector.str.startswith("ctrl:random")].acc.mean()])
        else:
            v = g[g.vector == key].acc
        vals.append(v.iloc[0] if len(v) else np.nan)
    ax.bar(np.arange(len(tr)) + j * w, vals, w, label=lab,
           color=[COL[r] for r in tr] if key == "own" else c, edgecolor="k", lw=.3)
ax.set_xticks(np.arange(len(tr)) + w * (len(cats) - 1) / 2)
ax.set_xticklabels([SHORT[r] for r in tr])
ax.set_ylabel("accuracy, corrupted context (test)")
ax.set_ylim(0, 1)
ax.legend(fontsize=7, ncol=2)
ax.set_title(f"Recovery on corrupted context: own rule FV vs controls ({MODEL})")
fig.tight_layout()
fig.savefig(os.path.join(fig_dir, "recovery.png"), dpi=150)
plt.close(fig)

# 4. specificity matrix (per-rule heads and shared heads)
for tag, prefix in (("per_rule_heads", "fv:"), ("shared_heads", "shared:")):
    rows_v = [r for r in rules if (prefix == "fv:" or r != "copy")]
    extra = [("ctrl:mean_of_rules", "mean"), ("ctrl:antonym", "antonym")] + [("random", "random")] if prefix == "fv:" else []
    labels = [SHORT[r] for r in rows_v] + [e[1] for e in extra] + ["none"]
    M = np.full((len(labels), len(tr)), np.nan)
    for j, t in enumerate(tr):
        g = rec[(rec.target_rule == t) & (rec.context == "corrupted")]
        for i, r in enumerate(rows_v):
            v = g[g.vector == f"{prefix}{r}"].acc
            if len(v):
                M[i, j] = v.iloc[0]
        for i, (key, _) in enumerate(extra):
            v = g[g.vector.str.startswith("ctrl:random")].acc.mean() if key == "random" else g[g.vector == key].acc
            M[len(rows_v) + i, j] = v if key == "random" else (v.iloc[0] if len(v) else np.nan)
        M[-1, j] = g[g.vector == "none"].acc.iloc[0]
    fig, ax = plt.subplots(figsize=(1.2 * len(tr) + 2, .45 * len(labels) + 1.5))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color="w" if M[i, j] < .6 else "k")
    ax.set_xticks(range(len(tr)), [SHORT[t] for t in tr])
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("test prompts of rule (corrupted context); score = that rule's answer")
    ax.set_ylabel("injected vector")
    ax.set_title(f"Rule specificity ({tag.replace('_', ' ')})")
    fig.colorbar(im, ax=ax, shrink=.8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"specificity_{tag}.png"), dpi=150)
    plt.close(fig)

# 5. ambiguous items
amb = pd.read_csv(os.path.join(run, "ambiguous.csv"))
for ctx in ("corrupted", "full"):
    pairs = amb.pair.unique()
    fig, axs = plt.subplots(1, len(pairs), figsize=(2.6 * len(pairs), 3.6), sharey=True)
    for ax, pr in zip(np.atleast_1d(axs), pairs):
        r, a = pr.split("|")
        g = amb[(amb.pair == pr) & (amb.context == ctx)]
        order = ["none"] + [f"fv:{k}" for k in (r, a) if f"fv:{k}" in set(g.vector)] + ["ctrl:mean_of_rules"]
        g = g.set_index("vector").reindex([o for o in order if o in set(g.vector)])
        x = np.arange(len(g))
        ax.bar(x, g.rate_rule, color=COL[r], label=f"{SHORT[r]} answer")
        ax.bar(x, g.rate_alt, bottom=g.rate_rule, color=COL[a], label=f"{SHORT[a]} answer")
        ax.bar(x, g.rate_other, bottom=g.rate_rule + g.rate_alt, color="#dddddd", label="other")
        ax.set_xticks(x, [v.replace("fv:", "+").replace("ctrl:mean_of_rules", "+mean").replace("none", "none")
                          .replace("distribute_three", "dist3").replace("progression", "prog").replace("arithmetic", "arith")
                          .replace("constant", "const") for v in g.index], rotation=30, fontsize=7)
        ax.set_title(f"context {SHORT[r]} / alt {SHORT[a]}", fontsize=8)
        ax.legend(fontsize=6)
    np.atleast_1d(axs)[0].set_ylabel("share of answers")
    fig.suptitle(f"Ambiguous items, {ctx} context: which rule's answer does each FV pull out?")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"ambiguous_{ctx}.png"), dpi=150)
    plt.close(fig)

# 6. transplant dose-response (full context)
dose = pd.read_csv(os.path.join(run, "transplant_dose.csv"))
if len(dose):
    pairs = dose.pair.unique()
    fig, axs = plt.subplots(1, len(pairs), figsize=(2.8 * len(pairs), 3.2), sharey=True)
    for ax, pr in zip(np.atleast_1d(axs), pairs):
        r, a = pr.split("|")
        for inj, c, ls in (("alt", COL[a], "-"), ("rule", COL[r], "--"), ("random", "#999999", ":")):
            g = dose[(dose.pair == pr) & (dose.injected == inj)]
            if len(g):
                ax.plot(g.alpha, g.rate_alt, ls, color=c, marker="o", ms=3, label=f"+{inj} vector")
        ax.set_title(f"context {SHORT[r]} → answer {SHORT[a]}?", fontsize=8)
        ax.set_xlabel("strength α")
        ax.legend(fontsize=6)
    np.atleast_1d(axs)[0].set_ylabel(f"share answering the alternative rule")
    fig.suptitle("Rule transplant on intact context: inject the alternative rule's FV")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "transplant_dose.png"), dpi=150)
    plt.close(fig)

# 7. head overlap
heads = {r: set(map(tuple, h)) for r, h in S["heads"].items()}
if ant_cie:
    a = pd.read_csv(ant_cie).sort_values("cie_mean", ascending=False).head(10)
    heads["antonym"] = set(zip(a.layer, a["head"]))
names = list(heads)
J = np.array([[len(heads[x] & heads[y]) / len(heads[x] | heads[y]) for y in names] for x in names])
fig, ax = plt.subplots(figsize=(4.8, 4))
im = ax.imshow(J, cmap="Greys", vmin=0, vmax=1)
for i in range(len(names)):
    for j in range(len(names)):
        ax.text(j, i, f"{J[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w" if J[i, j] > .5 else "k")
ax.set_xticks(range(len(names)), [SHORT.get(n, n) for n in names], rotation=45)
ax.set_yticks(range(len(names)), [SHORT.get(n, n) for n in names])
ax.set_title("Top-10 head overlap (Jaccard)")
fig.tight_layout()
fig.savefig(os.path.join(fig_dir, "head_overlap.png"), dpi=150)
plt.close(fig)
pd.DataFrame(J, index=names, columns=names).to_csv(os.path.join(run, "head_overlap_with_antonym.csv"))
print("figures in", fig_dir)
