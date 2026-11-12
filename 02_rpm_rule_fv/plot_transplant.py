"""Figures for transplant2.py: python plot_transplant.py <v2_transplant_dir>

transplant_curves.png  share answering the progression rule vs alpha, every intervention and context
demo_bars.png          A-1 demo: one item, corrupted context, P(dist3 answer) / P(prog answer) with no
                       vector, +v_dist3, +v_prog; the item-set rates are printed under the bars
demo_matrix.png        the same item rendered RAVEN-style, context rows greyed (labels shuffled)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from render_raven import render

run = sys.argv[1]
fd = os.path.join(run, "figs")
os.makedirs(fd, exist_ok=True)
_args = os.path.join(run, "args.json")
MODEL = os.path.basename(json.load(open(_args))["model"].rstrip("/")) if os.path.exists(_args) else "Qwen2.5-3B"
df = pd.read_csv(os.path.join(run, "transplant_items.csv"))
sm = pd.read_csv(os.path.join(run, "transplant_summary.csv"))
items = json.load(open(os.path.join(run, "items.json")))["items"]
A_D3, A_PR = 2.0, 3.0          # demo strengths (chosen from the summary: plateau of each curve)

# ---------- curves ----------
ctxs = ["corrupted", "full_K0", "full_K2"]
style = {"add_prog": ("#DD8452", "-", "+ v_prog,d"), "diff": ("#a0522d", "--", "+ (v_prog,d − v_dist3)"),
         "swap": ("#2a9d8f", "-", "head swap → prog means"), "swap_const": ("#4C72B0", ":", "head swap → const means (ctrl)"),
         "swap_rand": ("#8172B3", ":", "random heads → prog means (ctrl)"), "random": ("k", ":", "+ random direction (ctrl)")}
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, c in zip(axs, ctxs):
    g = sm[sm.context == c]
    base = g[g.intervention == "none"].rate_prog.iloc[0]
    for iv, (col, ls, lab) in style.items():
        h = g[g.intervention == iv].sort_values("alpha")
        if len(h):
            x, y = h.alpha.tolist(), h.rate_prog.tolist()
            if iv not in ("swap", "swap_const", "swap_rand"):
                x, y = [0.0] + x, [base] + y
            ax.plot(x, y, ls, color=col, marker="o", ms=3, label=lab)
    h = g[g.intervention == "add_dist3"].sort_values("alpha")
    ax.plot([0.0] + h.alpha.tolist(), [g[g.intervention == "none"].rate_dist3.iloc[0]] + h.rate_dist3.tolist(),
            "-", color="#55A868", marker="s", ms=3, label="+ v_dist3: share answering dist3")
    ax.set_title({"corrupted": "context labels shuffled (K=2)", "full_K0": "intact context, K=0",
                  "full_K2": "intact context, K=2"}[c], fontsize=9)
    ax.set_xlabel("α")
    ax.set_ylim(-0.03, 1.03)
axs[0].set_ylabel("share answering a+3d (progression)\n(green: share answering dist3)")
h_, l_ = axs[0].get_legend_handles_labels()
fig.suptitle(f"Rule transplant on Webb Fig. 2d items, n={df.item.nunique()} ({MODEL}); α = vector scale, for head swap = extrapolation beyond the prog mean", fontsize=9)
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.legend(h_, l_, fontsize=7, loc="lower center", ncol=4)
fig.savefig(os.path.join(fd, "transplant_curves.png"), dpi=150)
plt.close(fig)

# ---------- demo item ----------
c = df[df.context == "corrupted"]
piv = {}
for key, iv, a in (("none", "none", 0.0), ("d3", "add_dist3", A_D3), ("pr", "add_prog", A_PR)):
    piv[key] = c[(c.intervention == iv) & (c.alpha == a)].set_index("item")
ok = [i for i in piv["none"].index
      if piv["none"].loc[i, "follow"] != "prog" and piv["d3"].loc[i, "follow"] == "dist3" and piv["pr"].loc[i, "follow"] == "prog"]
score = {i: min(piv["d3"].loc[i, "p_dist3"], piv["pr"].loc[i, "p_prog"]) for i in ok}
webb = [i for i in ok if items[i]["d"] == 2 and items[i]["a_d3"] == 2]          # the exact Webb example, if present
pick = max(webb or ok, key=lambda i: score[i])
it = items[pick]
rate = lambda iv, a, col: sm[(sm.context == "corrupted") & (sm.intervention == iv) & (sm.alpha == a)][col].iloc[0]
fig, ax = plt.subplots(figsize=(5.2, 3.4))
x = np.arange(3)
pd3 = [piv[k].loc[pick, "p_dist3"] for k in ("none", "d3", "pr")]
ppr = [piv[k].loc[pick, "p_prog"] for k in ("none", "d3", "pr")]
ax.bar(x - .18, pd3, .36, color="#55A868", label=f"P({it['a_d3']})  distribute-three")
ax.bar(x + .18, ppr, .36, color="#DD8452", label=f"P({it['a_pr']})  progression")
ax.set_xticks(x, ["no vector", "+ distribute-three", "+ progression"])
ax.set_ylim(0, 1)
ax.set_ylabel("probability of the answer token")
ax.legend(fontsize=7, loc="upper left")
ax.set_title("Same puzzle, context labels shuffled: plug in a rule", fontsize=9)
txt = (f"all {df.item.nunique()} items: dist3 answer {rate('none', 0.0, 'rate_dist3'):.0%} → {rate('add_dist3', A_D3, 'rate_dist3'):.0%} with +dist3 (α={A_D3:g}); "
       f"prog answer {rate('none', 0.0, 'rate_prog'):.0%} → {rate('add_prog', A_PR, 'rate_prog'):.0%} with +prog (α={A_PR:g}),\n"
       f"{rate('random', A_PR, 'rate_prog'):.0%} with a random direction of the same norm")
fig.text(0.5, -0.04, txt, ha="center", fontsize=6.5, color="#444")
fig.tight_layout()
fig.savefig(os.path.join(fd, "demo_bars.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
q = it["ctx"]["corrupted"].split("\n\n")[-1].split("\n")
rows = [[int(v.strip("[] ")) for v in r.split("] [")] for r in q[:2]]
m = rows + [[it["matrix"][2][0], it["matrix"][2][1], 0]]
render(m, os.path.join(fd, "demo_matrix.png"), answer_options=[it["a_d3"], it["a_pr"]],
       highlight=["distribute_three", "progression"], rule="distribute_three", grey_rows=(0, 1),
       title="grey rows: labels shuffled (+2 solved matrices, also shuffled)")
json.dump({"item": pick, "d": it["d"], "matrix_true": it["matrix"], "corrupted_query_matrix": m,
           "p": {"none": [pd3[0], ppr[0]], "dist3": [pd3[1], ppr[1]], "prog": [pd3[2], ppr[2]]}},
          open(os.path.join(fd, "demo_item.json"), "w"), indent=1)
print("demo item", pick, it["matrix"], "candidates", len(ok), "webb-exact", len(webb))
print("figures in", fd)
