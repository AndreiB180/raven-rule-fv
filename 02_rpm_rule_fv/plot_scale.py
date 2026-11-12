"""Scale overview figure (3B / 7B / 14B / 32B): python plot_scale.py <results root> <out.png>

Four small multiples on one 0-1 accuracy axis each: (a) dist3 vector vs other vectors, (b) d-specific vs
mixed-d progression vector, (c) rule transplant on intact context, (d) constant recovery vs number of heads.
Reads scale_summary.csv and k_sweep_all.csv written by scale_summary.py / the k sweep.
Colours: categorical slots 1-3 of the reference palette (validated all-pairs), controls in muted ink;
(d) uses the blue ordinal ramp (steps 250/400/550/700) because model size is ordered.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root, out = sys.argv[1], sys.argv[2]
S = pd.read_csv(os.path.join(root, "scale_summary.csv"), index_col=0)
K = pd.read_csv(os.path.join(root, "k_sweep_all.csv"))
SIZES = ["3B", "7B", "14B", "32B"]
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
MUTED, INK, INK2, GRID, AXIS, SURF = "#898781", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"
RAMP = {"3B": "#86b6ef", "7B": "#3987e5", "14B": "#1c5cab", "32B": "#0d366b"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "figure.facecolor": SURF,
                     "axes.facecolor": SURF})


def row(name):
    return [float(S.loc[name, s]) for s in SIZES]


def panel(ax, title, series, note=None):
    x = np.arange(len(SIZES))
    for lab, ys, col, dashed in series:
        ax.plot(x, ys, color=col, lw=2, ls="--" if dashed else "-", marker="o", ms=5,
                markeredgecolor=SURF, markeredgewidth=1.2, zorder=3)
        ax.text(x[-1] + 0.12, ys[-1], lab, color=INK2, fontsize=7.5, va="center", ha="left")
    ax.set_xticks(x, SIZES)
    ax.set_xlim(-0.25, len(SIZES) - 1 + 1.35)
    style(ax, title, note)


def style(ax, title, note=None, note_y=-0.17):
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold")
    if note:
        ax.text(0, note_y, note, transform=ax.transAxes, fontsize=6.8, color=MUTED, va="top")


fig, axs = plt.subplots(2, 2, figsize=(9.6, 7.0))
panel(axs[0, 0], "(a) distribute-three has its own vector", [
    ("own vector", row("distribute_three: own FV"), C1, False),
    ("best other rule's vector", row("distribute_three: best other vector"), C2, False),
    ("random heads", row("distribute_three: random heads"), MUTED, True)],
    "accuracy on shuffled dist3 prompts after injection\n(top-10 heads); random heads = no-vector level")
panel(axs[0, 1], "(b) progression: one vector per step d", [
    ("vector of the same d", row("prog by d: own (mean of 4 d)"), C1, False),
    ("one vector for all d", row("prog by d: pooled vector (mean of 4 d)"), C2, False),
    ("no vector", row("prog by d: none (mean of 4 d)"), MUTED, True)],
    "accuracy on shuffled progression prompts,\nmean over d = -2, -1, +1, +2 (alpha = 3)")
ctrl = np.maximum(row("transplant K=2: swap const means (ctrl, max)"), row("transplant K=2: random heads (ctrl, max over a<=4)"))
panel(axs[1, 0], "(c) rule transplant on intact context (2 -> 8)", [
    ("head swap, alpha = 2", row("transplant K=2: head swap a=2 -> prog"), C1, False),
    ("head swap, alpha = 0.5", row("transplant K=2: head swap a=0.5 -> prog"), C2, False),
    ("controls (max)", list(ctrl), MUTED, True)],
    "share of 100 Webb-type items answered by progression;\ncontrols: same heads <- constant means, random heads")
ax = axs[1, 1]
g = K[K.rule == "constant"]
ks = sorted(g.k.unique())
for s in SIZES:
    h = g[g["size"] == s].sort_values("k")
    ax.plot(np.log2(h.k), h.test_fv, color=RAMP[s], lw=2, marker="o", ms=5, markeredgecolor=SURF, markeredgewidth=1.2,
            label=s, zorder=3)
rnd = g.groupby("k").test_random.max().reindex(ks)
ax.plot(np.log2(ks), rnd.values, color=MUTED, lw=2, ls="--", marker="o", ms=4, markeredgecolor=SURF, label="random heads (max)")
ax.set_xticks(np.log2(ks), [str(k) for k in ks])
ax.set_xlabel("number of heads in the vector (k)")
ax.legend(fontsize=7, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.07), ncol=2, handlelength=2.2, columnspacing=1.2)
style(ax, "(d) constant needs more heads in bigger models",
      "accuracy on shuffled constant prompts;\n32B heads chosen by attribution patching", note_y=-0.25)
fig.suptitle("Qwen2.5 base, 3B / 7B / 14B / 32B: what holds and what changes with scale", x=0.01, ha="left",
             fontsize=10.5, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0.02, 1, 0.96), h_pad=4.0, w_pad=1.0)
fig.savefig(out, dpi=200)
print("wrote", out)
