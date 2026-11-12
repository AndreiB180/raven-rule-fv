"""Figures for the v2 runs: python plot_v2.py <prog_succ_dir> <position_patch_dir>"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import pandas as pd

ps, pp = sys.argv[1], sys.argv[2]
MODEL = os.path.basename(json.load(open(os.path.join(ps, "config.json")))["args"]["model"].rstrip("/"))
COL = {"constant": "#4C72B0", "progression": "#DD8452", "distribute_three": "#55A868", "arithmetic": "#C44E52", "copy": "#8172B3"}
SHORT = {"constant": "const", "progression": "prog", "distribute_three": "dist3", "arithmetic": "arith", "copy": "copy"}

# ---------- prog_succ ----------
fd = os.path.join(ps, "figs")
os.makedirs(fd, exist_ok=True)
cr = pd.read_csv(os.path.join(ps, "cross.csv"))
DS = ["-2", "-1", "+1", "+2"]
tg = [f"prog:{d}" for d in DS] + [f"plus:{d}" for d in DS]
vec_order = ["none", "prog:pooled"] + [f"prog:{d}" for d in DS] + [f"prog:{d}@pooledheads" for d in DS] + \
            ["plus:pooled"] + [f"plus:{d}" for d in DS] + ["random"]
for a in sorted(cr.alpha.unique()):
    g = cr[cr.alpha == a].copy()
    g.loc[g.vector.str.startswith("random"), "vector"] = "random"
    M = g.groupby(["vector", "target"]).acc.mean().unstack().reindex(index=vec_order, columns=tg)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(M.values, cmap="viridis", vmin=0, vmax=1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="w" if v < .6 else "k")
    ax.set_xticks(range(len(tg)), [t.replace("prog:", "prog d=").replace("plus:", "+k k=") for t in tg], rotation=40, ha="right")
    ax.set_yticks(range(len(vec_order)), [v.replace("@pooledheads", " (pooled heads)") for v in vec_order])
    ax.axvline(3.5, color="w", lw=2)
    ax.set_xlabel("corrupted test prompts of task")
    ax.set_ylabel(f"injected vector (x{a:g})")
    ax.set_title(f"Progression vs +k vectors, cross-injection, α={a:g} ({MODEL})")
    fig.colorbar(im, ax=ax, shrink=.7)
    fig.tight_layout()
    fig.savefig(os.path.join(fd, f"cross_alpha{a:g}.png"), dpi=150)
    plt.close(fig)

# alpha sweep on progression targets: pooled vs d-specific vs +k(d)
fig, axs = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
for ax, d in zip(axs, DS):
    g = cr[cr.target == f"prog:{d}"]
    for v, c, lab in (("prog:pooled", "#999999", "prog pooled"), (f"prog:{d}", COL["progression"], f"prog d={d}"),
                      (f"prog:{d}@pooledheads", "#a0522d", f"prog d={d}, pooled heads"), (f"plus:{d}", "#2a9d8f", f"+k k={d}")):
        h = g[g.vector == v].sort_values("alpha")
        ax.plot(h.alpha, h.acc, marker="o", ms=3, color=c, label=lab)
    r = g[g.vector.str.startswith("random")].groupby("alpha").acc.mean()
    ax.plot(r.index, r.values, ":", color="k", label="random heads")
    ax.axhline(g[g.vector == "none"].acc.iloc[0], color="k", lw=.8, ls="--", label="no vector")
    ax.set_title(f"progression, d={d}")
    ax.set_xlabel("α")
axs[0].set_ylabel("accuracy, corrupted context")
axs[-1].legend(fontsize=6)
fig.suptitle(f"Progression recovery vs vector strength ({MODEL})")
fig.tight_layout()
fig.savefig(os.path.join(fd, "prog_alpha.png"), dpi=150)
plt.close(fig)

# transplant
tr = pd.read_csv(os.path.join(ps, "transplant.csv"))
Ks = sorted(tr.K.unique())
fig, axs = plt.subplots(1, len(Ks), figsize=(4.6 * len(Ks), 3.4), sharey=True)
for ax, K in zip(np.atleast_1d(axs), Ks):
    for v, c in (("prog:d", COL["progression"]), ("prog:d@pooledheads", "#a0522d"), ("prog:pooled", "#999999"),
                 ("plus:d", "#2a9d8f"), ("random0", "k")):
        h = tr[(tr.K == K) & (tr.vector == v)].sort_values("alpha")
        ax.plot(h.alpha, h.rate_prog, marker="o", ms=3, color=c, ls=":" if v == "random0" else "-",
                label=v.replace("random0", "random heads").replace(":d", " (d-matched)").replace("@pooledheads", ", pooled heads"))
    ax.set_title(f"intact dist3 context, K={K}", fontsize=9)
    ax.set_xlabel("α")
axs[0].set_ylabel("share answering a+3d (progression)")
np.atleast_1d(axs)[-1].legend(fontsize=7)
fig.suptitle(f"Rule transplant (Webb Fig. 2d items), {MODEL}", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(fd, "transplant.png"), dpi=150)
plt.close(fig)

# head overlap / CIE correlation
for f, title in (("head_jaccard.csv", "Top-10 head overlap (Jaccard)"), ("cie_corr.csv", "CIE map correlation over all heads")):
    J = pd.read_csv(os.path.join(ps, f), index_col=0)
    keep = [k for k in J.index if "@" not in k]
    J = J.loc[keep, keep]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(J.values, cmap="Greys" if "jac" in f else "RdBu_r", vmin=0 if "jac" in f else -1, vmax=1)
    for i in range(len(J)):
        for j in range(len(J)):
            ax.text(j, i, f"{J.values[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="w" if abs(J.values[i, j]) > .6 else "k")
    ax.set_xticks(range(len(J)), J.columns, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(J)), J.index, fontsize=7)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=.7)
    fig.tight_layout()
    fig.savefig(os.path.join(fd, f.replace(".csv", ".png")), dpi=150)
    plt.close(fig)

# errors
er = pd.read_csv(os.path.join(ps, "errors.csv"))
tab = er.groupby("d").cat.value_counts(normalize=True).unstack().fillna(0)
cats = [c for c in ["correct", "copy_q1", "copy_q0", "label_row_above", "label_row_2above", "other_label", "other"] if c in tab]
tab = tab[cats]
fig, ax = plt.subplots(figsize=(6, 3))
left = np.zeros(len(tab))
for c, colr in zip(cats, plt.cm.tab10.colors):
    ax.barh([f"d={d:+d}" for d in tab.index], tab[c], left=left, color=colr, label=c)
    left += tab[c].values
ax.set_xlabel("share of answers, corrupted progression prompts, no vector")
ax.legend(fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.3))
fig.tight_layout()
fig.savefig(os.path.join(fd, "errors.png"), dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------- position patch ----------
fd2 = os.path.join(pp, "figs")
os.makedirs(fd2, exist_ok=True)
Z = np.load(os.path.join(pp, "patch.npz"))
lay = json.load(open(os.path.join(pp, "layout.json")))
rules = [str(r) for r in Z["rules"]]
groups = [str(g) for g in Z["groups"]]
toks = lay["tokens"]
T = len(toks)
grid = f"{rules[0]}__P" in Z.files                  # absent when position_patch.py ran with --groups_only
fig, axs = plt.subplots(len(rules), 1, figsize=(14, 2.6 * len(rules)), sharex=True) if grid else (None, [])
for ax, r in zip(np.atleast_1d(axs), rules if grid else []):
    P, pc, pr = Z[f"{r}__P"], Z[f"{r}__p_clean"], Z[f"{r}__p_cor"]
    R = (P.mean(0) - pr.mean()) / (pc.mean() - pr.mean())
    im = ax.imshow(np.clip(R, 0, 1), aspect="auto", cmap="magma", norm=PowerNorm(0.5, vmin=0, vmax=1), origin="lower")
    for x in lay["labels"]:
        ax.axvline(x, color="c", lw=.4, alpha=.5)
    ax.set_ylabel(f"{SHORT[r]}\nlayer")
    fig.colorbar(im, ax=ax, pad=.01, label="recovery")
if grid:
    xt = [t.replace("\n", "⏎") for t in toks]
    np.atleast_1d(axs)[-1].set_xticks(range(T), xt, fontsize=5, rotation=90)
    fig.suptitle(f"Patching the clean residual stream into the corrupted run, one position at a time ({MODEL}); cyan: label digits; colour scale sqrt")
    fig.tight_layout()
    fig.savefig(os.path.join(fd2, "position_heatmap.png"), dpi=170)
    plt.close(fig)

show = [("labels+row_ends", "labels + row ends (all context rows)", "-"), ("query_matrix_labels+ends", "query-matrix labels + ends", "--"),
        ("shot_labels+ends", "solved-matrix labels + ends", ":"), ("query_row_all_but_last", "query row (except final token)", "-."),
        ("final_token", "final token", "-")]
fig, axs = plt.subplots(1, len(rules), figsize=(3.6 * len(rules), 3.2), sharey=True)
for ax, r in zip(np.atleast_1d(axs), rules):
    PG, pc, pr = Z[f"{r}__PG"], Z[f"{r}__p_clean"], Z[f"{r}__p_cor"]
    R = (PG.mean(0) - pr.mean()) / (pc.mean() - pr.mean())
    for g, lab, ls in show:
        ax.plot(R[:, groups.index(g)], ls=ls, lw=1.6 if g == "final_token" else 1.1,
                color="k" if g == "final_token" else None, label=lab)
    ax.set_title(SHORT[r])
    ax.set_xlabel("layer patched")
    ax.axhline(0, color="#ccc", lw=.6)
np.atleast_1d(axs)[0].set_ylabel("normalised recovery of P(answer)")
np.atleast_1d(axs)[-1].legend(fontsize=6)
fig.suptitle(f"Where is the rule? Grouped residual patching, clean → corrupted ({MODEL})")
fig.tight_layout()
fig.savefig(os.path.join(fd2, "position_groups.png"), dpi=150)
plt.close(fig)
print("figures in", fd, fd2)
