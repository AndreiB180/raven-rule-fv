"""Dose curves of the rule-transplant interventions (transplant2.py), per scale x context x intervention x alpha (11/09).

    python -I p7/alpha_curve.py [results dir] [out dir]      defaults: ../results and ../stats/p7, relative to this file

Reads only what transplant2.py saved (one row per item x context x intervention x alpha, 100 items per scale):
    results/v2_transplant/ (3B) and results/Qwen2.5-{7B,14B,32B}/v2_transplant/:
    transplant_items.csv (the data), items.json (item identity and d), transplant_summary.csv (cross-check only)
Writes alpha_curve.md, alpha_curve.json, alpha_curve.pdf, alpha_curve.png into the out dir and nothing else.

Definitions (as in transplant2.py and stats_analysis.py section A)
    follow   'prog' if the top-1 token is the progression answer a+3d, 'dist3' if it is the dist3 answer a, else 'other'
    share    k / n over the items of one cell, Wilson 95% interval (stats_analysis.wilson, same Z)
    grid     alpha in {0, 0.5, 1, 2, 3, 4, 6}. add_prog / add_dist3 / diff / random were run at alpha > 0 only: adding
             0 * v is the 'none' row, reported once per context. swap / swap_const / swap_rand were also run at alpha = 0
             (head outputs replaced by the means, no extrapolation).
Swap at alpha = 0 against none, per item, same context:
    delta = log(p_prog / p_dist3)[swap, alpha 0] - log(p_prog / p_dist3)[none]  (nats)
    p_prog and p_dist3 are full-vocabulary softmax probabilities of the two answer digits, so log(p_prog / p_dist3) is
    the logit gap between them. The model ran in bf16, so every delta lies on a 1/64-nat grid up to float32 rounding
    (checked: < 1e-5); deltas are rounded to that grid, which makes rounding noise an exact tie.
    Median with a bootstrap 95% interval over items (2000 resamples); Wilcoxon signed-rank p (scipy default: two-sided,
    zero differences dropped, as in stats_analysis.pair_margin); Holm within each model over its three contexts.
Headline alphas = the alphas of stats_analysis.py section A; HEADLINES states the grid rule each one satisfies.
    'Best alpha - headline alpha' per scale (paired, same items) is exploratory because the best alpha is picked on the
    same items: bootstrap 95% interval of the mean difference, exact sign test (= exact McNemar for 0/1 outcomes),
    Holm within each model over the comparisons it has (at most three).
Controls (swap_const, swap_rand, random): maximum over the run alphas <= 4 (swap controls: 0-4; random: 0.5-4) and the
    value at alpha = 6, next to the no-intervention rate.
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(EXP, "results")
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(EXP, "stats", "p7")
os.makedirs(out, exist_ok=True)

SIZES = [("3B", "."), ("7B", "Qwen2.5-7B"), ("14B", "Qwen2.5-14B"), ("32B", "Qwen2.5-32B")]
NAMES = [s for s, _ in SIZES]
CTXS = ["corrupted", "full_K0", "full_K2"]
IVS = ["none", "add_prog", "add_dist3", "diff", "random", "swap", "swap_const", "swap_rand"]
SWAPS = ("swap", "swap_const", "swap_rand")
CONTROLS = ("swap_const", "swap_rand", "random")
GRID = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0]
CTX_ZH = {"corrupted": "置灰", "full_K0": "完整 K=0", "full_K2": "完整 K=2"}
IV_ZH = {"none": "不注入", "add_prog": "+prog", "add_dist3": "+dist3", "diff": "差向量", "random": "随机方向",
         "swap": "头内容替换", "swap_const": "同组头→const", "swap_rand": "随机头→prog"}
# cells that stats_tables.md section A reports (bold in the full table): (context, intervention, alpha, share)
TABLE_A = {("corrupted", "add_prog", 3.0, "prog"), ("corrupted", "random", 3.0, "prog"), ("full_K2", "swap", 2.0, "prog"),
           ("full_K2", "swap_const", 2.0, "prog"), ("full_K2", "swap_rand", 2.0, "prog"),
           ("corrupted", "add_dist3", 2.0, "dist3"), ("corrupted", "random", 2.0, "dist3"),
           ("full_K2", "swap", 0.5, "prog"), ("full_K0", "swap", 0.5, "prog")}
# headline alphas of section A and the grid rule each one is checked against
HEADLINES = [  # key, context, intervention, share, alpha used in section A, rule
    ("swap_full_K2", "full_K2", "swap", "prog", 2.0, "smallest alpha with >= 96% at all four scales"),
    ("add_prog_corrupted", "corrupted", "add_prog", "prog", 3.0, "alpha with the highest 3B share"),
    ("add_dist3_corrupted", "corrupted", "add_dist3", "dist3", 2.0, "smallest alpha at which 3B reaches its maximum"),
]
CTRL_HEADLINE = {("swap_const", "full_K2", "prog"): 2.0, ("swap_rand", "full_K2", "prog"): 2.0,
                 ("random", "corrupted", "prog"): 3.0, ("random", "corrupted", "dist3"): 2.0}
Z = 1.959963984540054
B = 2000
rng = np.random.default_rng(0)


# ---------- helpers (wilson / holm / fmt_p copied from stats_analysis.py) ----------
def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    den = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / den
    h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def fmt_p(p):
    return "< 0.001" if p < 1e-3 else f"{p:.3f}"


def md5(path=None, text=None):
    return hashlib.md5(open(path, "rb").read() if path else text.encode()).hexdigest()


def grid_of(iv):
    return [0.0] if iv == "none" else (GRID if iv in SWAPS else GRID[1:])


def ci(w):                                   # Wilson triple -> "86 [78, 91]" (percent)
    return f"{100 * w[0]:.0f} [{100 * w[1]:.0f}, {100 * w[2]:.0f}]"


def pc(x):
    return f"{100 * x:.0f}"


def fa(a):
    return f"{a:g}"


def fl(x):
    return [float(v) for v in x]


# ---------- load and self-check ----------
T, INP = {}, {}
for name, sub in SIZES:
    d = os.path.join(root, sub, "v2_transplant")
    f = os.path.join(d, "transplant_items.csv")
    t = pd.read_csv(f, dtype={"top": str})
    assert not t.duplicated(["item", "context", "intervention", "alpha"]).any(), name
    fol = np.where(t.top == t.a_prog.astype(str), "prog", np.where(t.top == t.a_dist3.astype(str), "dist3", "other"))
    assert (fol == t.follow.to_numpy(dtype=object)).all(), f"{name}: follow column differs from top vs a_prog / a_dist3"
    combos = set(map(tuple, t[["context", "intervention", "alpha"]].drop_duplicates().itertuples(index=False)))
    assert combos == {(c, iv, a) for c in CTXS for iv in IVS for a in grid_of(iv)}, f"{name}: unexpected grid"
    items = json.load(open(os.path.join(d, "items.json")))["items"]
    g = t.groupby("item")[["d", "a_dist3", "a_prog"]].first()
    assert len(items) == len(g) == t.item.nunique()
    for i, it in enumerate(items):
        q = it["matrix"][2]
        assert (g.loc[i, "d"], g.loc[i, "a_dist3"], g.loc[i, "a_prog"]) == (it["d"], it["a_d3"], it["a_pr"])
        assert q[0] == it["a_d3"] + it["d"] and q[1] == it["a_d3"] + 2 * it["d"] and it["a_pr"] == it["a_d3"] + 3 * it["d"]
    T[name] = t
    INP[name] = {"items_csv": os.path.relpath(f, EXP), "md5": md5(f), "rows": len(t), "n_items": len(items),
                 "items_matrix_md5": md5(text=json.dumps([it["matrix"] for it in items])),
                 "d_counts": {str(k): int(v) for k, v in pd.Series([it["d"] for it in items]).value_counts().sort_index().items()}}
same_items = {f"{a}={b}": INP[a]["items_matrix_md5"] == INP[b]["items_matrix_md5"]
              for i, a in enumerate(NAMES) for b in NAMES[i + 1:]}

# ---------- 1. every cell: share following prog / dist3 ----------
CELL, FL, rows = {}, {}, []
for name, t in T.items():
    sm = pd.read_csv(os.path.join(root, dict(SIZES)[name], "v2_transplant", "transplant_summary.csv"))
    sm = sm.set_index(["context", "intervention", "alpha"])
    for ctx in CTXS:
        for iv in IVS:
            for a in grid_of(iv):
                f = t[(t.context == ctx) & (t.intervention == iv) & (t.alpha == a)].set_index("item").sort_index().follow
                FL[(name, ctx, iv, a)] = f
                n, kp, kd = len(f), int((f == "prog").sum()), int((f == "dist3").sum())
                s = sm.loc[(ctx, iv, a)]
                assert int(s.n) == n and abs(s.rate_prog - kp / n) < 1e-12 and abs(s.rate_dist3 - kd / n) < 1e-12
                r = {"model": name, "context": ctx, "intervention": iv, "alpha": a, "n": n, "k_prog": kp, "k_dist3": kd,
                     "k_other": n - kp - kd, "prog": fl(wilson(kp, n)), "dist3": fl(wilson(kd, n))}
                CELL[(name, ctx, iv, a)] = r
                rows.append(r)
N_CELLS = len(rows)
HALF = max((r[c][2] - r[c][1]) / 2 for r in rows for c in ("prog", "dist3"))
assert all(r["n"] == 100 for r in rows)


def share(name, ctx, iv, a, col="prog"):
    r = CELL[(name, ctx, iv, a)]
    return r[f"k_{col}"] / r["n"]


def w(name, ctx, iv, a, col="prog"):
    return CELL[(name, ctx, iv, a)][col]


# ---------- 2. swap at alpha = 0 vs none: per-item change of log(p_prog / p_dist3) ----------
S0, max_grid_dev = {}, 0.0
for name, t in T.items():
    S0[name] = {}
    for ctx in CTXS:
        a = t[(t.context == ctx) & (t.intervention == "swap") & (t.alpha == 0)].set_index("item").sort_index()
        b = t[(t.context == ctx) & (t.intervention == "none")].set_index("item").sort_index()
        assert (a.index == b.index).all()
        la = (np.log(a.p_prog) - np.log(a.p_dist3)).to_numpy()
        lb = (np.log(b.p_prog) - np.log(b.p_dist3)).to_numpy()
        raw = la - lb
        dl = np.round(raw * 64) / 64
        max_grid_dev = max(max_grid_dev, float(np.abs(raw - dl).max()))
        n = len(dl)
        bs = np.median(dl[rng.integers(0, n, (B, n))], 1)
        p = stats.wilcoxon(dl).pvalue if np.any(dl != 0) else 1.0
        S0[name][ctx] = {"n": n, "median": float(np.median(dl)), "ci": fl(np.percentile(bs, [2.5, 97.5])), "mean": float(dl.mean()),
                         "n_toward_prog": int((dl > 0).sum()), "n_toward_dist3": int((dl < 0).sum()), "n_tie": int((dl == 0).sum()),
                         "n_abs_le_0.25": int((np.abs(dl) <= 0.25).sum()), "n_gt_0.25": int((dl > 0.25).sum()),
                         "n_lt_-0.25": int((dl < -0.25).sum()),
                         "min": float(dl.min()), "max": float(dl.max()), "p_wilcoxon": float(p),
                         "median_logratio_none": float(np.median(lb)), "median_logratio_swap0": float(np.median(la)),
                         "n_pprog_gt_pdist3_none": int((lb > 0).sum()), "n_pprog_gt_pdist3_swap0": int((la > 0).sum())}
    for ctx, q in zip(CTXS, holm([S0[name][c]["p_wilcoxon"] for c in CTXS])):
        S0[name][ctx]["p_holm"] = float(q)
assert max_grid_dev < 1e-5, max_grid_dev

# ---------- 3. headline alphas against the grid ----------
HL, comps = {}, {s: [] for s in NAMES}
for key, ctx, iv, col, a_head, rule in HEADLINES:
    al = grid_of(iv)
    if key == "swap_full_K2":
        ok = [a for a in al if all(CELL[(s, ctx, iv, a)][f"k_{col}"] >= 0.96 * CELL[(s, ctx, iv, a)]["n"] for s in NAMES)]
        a_rule = min(ok) if ok else None
    else:
        k3 = {a: CELL[("3B", ctx, iv, a)][f"k_{col}"] for a in al}
        ok = [a for a in al if k3[a] == max(k3.values())]
        a_rule = (ok[0] if len(ok) == 1 else None) if key == "add_prog_corrupted" else min(ok)
    e = {"context": ctx, "intervention": iv, "share": col, "alpha_section_A": a_head, "rule": rule,
         "alphas_meeting_rule": ok, "alpha_by_rule": a_rule, "matches": a_rule == a_head, "grid": al,
         "min_over_scales_by_alpha": {fa(a): float(min(share(s, ctx, iv, a, col) for s in NAMES)) for a in al}, "scales": {}}
    for s in NAMES:
        ks = {a: CELL[(s, ctx, iv, a)][f"k_{col}"] for a in al}
        best = [a for a in al if ks[a] == max(ks.values())]
        e["scales"][s] = {"at_headline": w(s, ctx, iv, a_head, col), "best": w(s, ctx, iv, best[0], col), "best_alphas": best,
                          "by_alpha": {fa(a): w(s, ctx, iv, a, col) for a in al}}
        if a_head not in best:                       # exploratory: best alpha (smallest of ties) vs headline alpha
            x = (FL[(s, ctx, iv, best[0])] == col).astype(float) - (FL[(s, ctx, iv, a_head)] == col).astype(float)
            x = x.to_numpy()
            bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
            pos, neg = int((x > 0).sum()), int((x < 0).sum())
            c = {"alpha_best": best[0], "diff": float(x.mean()), "ci": fl(np.percentile(bs, [2.5, 97.5])),
                 "n_best_only": pos, "n_headline_only": neg, "p_sign": float(stats.binomtest(pos, pos + neg, 0.5).pvalue)}
            e["scales"][s]["best_minus_headline"] = c
            comps[s].append(c)
    HL[key] = e
for s in NAMES:
    for c, q in zip(comps[s], holm([c["p_sign"] for c in comps[s]])):
        c["p_holm"] = float(q)

# ---------- 4. controls: maximum over alpha <= 4 and the value at alpha = 6 ----------
CT = {}
for s in NAMES:
    for ctx in CTXS:
        for iv in CONTROLS:
            for col in ("prog", "dist3"):
                al = [a for a in grid_of(iv) if a <= 4]
                ks = {a: CELL[(s, ctx, iv, a)][f"k_{col}"] for a in al}
                amax = [a for a in al if ks[a] == max(ks.values())]
                CT[(s, ctx, iv, col)] = {"alphas": al, "max_le4": w(s, ctx, iv, amax[0], col), "argmax": amax,
                                         "at6": w(s, ctx, iv, 6.0, col), "none": w(s, ctx, "none", 0.0, col),
                                         "section_A_alpha": CTRL_HEADLINE.get((iv, ctx, col))}


def where_max(iv, col, key):
    """Largest control share over scales x contexts and where it occurs (all ties)."""
    v = max(CT[(s, c, iv, col)][key][0] for s in NAMES for c in CTXS)
    locs = []
    for s in NAMES:
        for c in CTXS:
            e = CT[(s, c, iv, col)]
            if e[key][0] == v:
                al = e["argmax"] if key == "max_le4" else [6.0]
                locs.append((s, c, al, e["none"][0]))
    return v, locs


# ---------- figure ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 7,
                     "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.6, "axes.labelcolor": "#0b0b0b",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.minor.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.8})
RAMP = {"3B": "#86b6ef", "7B": "#3987e5", "14B": "#1c5cab", "32B": "#0d366b"}   # same ramp as stats/crossing_bands.png
INK, INK2, GRIDC = "#0b0b0b", "#52514e", "#e1e0d9"
DASH = (0, (3.2, 1.6))
XN = -1.15                                                   # x position of the no-intervention markers
DODGE = dict(zip(NAMES, (-0.27, -0.09, 0.09, 0.27)))        # small horizontal offsets so equal values stay visible
STYLE = {"swap": dict(ls="-", lw=1.3, marker="o", ms=3.4, mew=0.5, z=4),
         "swap_const": dict(ls=DASH, lw=0.9, marker="s", ms=3.0, mew=0.8, z=3),
         "swap_rand": dict(ls=DASH, lw=0.9, marker="^", ms=3.4, mew=0.8, z=3)}
TITLE = {"corrupted": "Corrupted context (K=2)", "full_K0": "Full context, K=0", "full_K2": "Full context, K=2"}
fig, axs = plt.subplots(1, 3, figsize=(5.5, 2.75), sharey=True)
for ax, ctx in zip(axs, CTXS):
    for y in (0.25, 0.5, 0.75, 1.0):
        ax.axhline(y, color=GRIDC, lw=0.5, zorder=0)
    ax.axvline(-0.55, color="#c3c2b7", lw=0.6, zorder=0)
    for iv in ("swap_const", "swap_rand", "swap"):
        st = STYLE[iv]
        for s in NAMES:
            ys = [share(s, ctx, iv, a) for a in GRID]
            filled = iv == "swap"
            ax.plot(GRID, ys, ls=st["ls"], lw=st["lw"], color=RAMP[s], marker=st["marker"], ms=st["ms"],
                    mfc=RAMP[s] if filled else "white", mec="white" if filled else RAMP[s], mew=st["mew"],
                    zorder=st["z"], clip_on=False, solid_capstyle="round", solid_joinstyle="round")
    for s in NAMES:
        ax.plot([XN + DODGE[s]], [share(s, ctx, "none", 0.0)], ls="none", marker="D", ms=3.0, color=RAMP[s], mec="white",
                mew=0.4, zorder=5, clip_on=False)
    ax.set_xlim(-1.75, 6.35)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xticks([XN, 0, 1, 2, 3, 4, 6], ["none", "0", "1", "2", "3", "4", "6"])
    ax.set_xticks([0.5], minor=True)
    ax.set_title(TITLE[ctx], loc="left", color=INK, pad=4)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
axs[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
axs[0].set_ylabel("share answering a+3d (progression)")
fig.subplots_adjust(left=0.105, right=0.995, top=0.91, bottom=0.345, wspace=0.09)
fig.text(0.55, 0.24, "alpha   (0 = heads set to the means;  > 0 = pushed further from the dist3 means)",
         ha="center", va="center", fontsize=7.5, color=INK)
h1 = [Line2D([], [], color=RAMP[s], lw=1.3, marker="o", ms=3.4, mec="white", mew=0.5) for s in NAMES]
l1 = [f"Qwen2.5-{s}" for s in NAMES]
h2 = [Line2D([], [], color=INK2, lw=1.3, marker="o", ms=3.4, mec="white", mew=0.5),
      Line2D([], [], color=INK2, lw=0.9, ls=DASH, marker="s", ms=3.0, mfc="white", mec=INK2, mew=0.8),
      Line2D([], [], color=INK2, lw=0.9, ls=DASH, marker="^", ms=3.4, mfc="white", mec=INK2, mew=0.8),
      Line2D([], [], color=INK2, ls="none", marker="D", ms=3.0, mec="white", mew=0.4)]
l2 = ["head swap, progression means", "control: same heads, constant means",
      "control: random heads, progression means", "no intervention"]
lg1 = fig.legend(h1, l1, loc="center", bbox_to_anchor=(0.55, 0.168), ncol=4, frameon=False, handlelength=2.2,
                 columnspacing=1.6, handletextpad=0.5, borderaxespad=0)
lg2 = fig.legend(h2, l2, loc="center", bbox_to_anchor=(0.55, 0.07), ncol=2, frameon=False, handlelength=2.2,
                 columnspacing=1.6, handletextpad=0.5, borderaxespad=0, labelspacing=0.35)
for lg in (lg1, lg2):
    for tx in lg.get_texts():
        tx.set_color(INK)
fig.canvas.draw()
small = [(tx.get_text(), tx.get_fontsize()) for tx in fig.findobj(matplotlib.text.Text) if tx.get_text() and tx.get_fontsize() < 7]
assert not small, f"text below 7 pt: {small}"
def outside(tx):
    bb, fb = tx.get_window_extent(), fig.bbox
    return bb.x0 < fb.x0 - 0.5 or bb.y0 < fb.y0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y1 > fb.y1 + 0.5


clipped = [tx.get_text() for tx in fig.findobj(matplotlib.text.Text) if tx.get_text() and tx.get_visible() and outside(tx)]
assert not clipped, f"text outside the figure: {clipped}"
assert tuple(fig.get_size_inches()) == (5.5, 2.75)
fig.savefig(os.path.join(out, "alpha_curve.pdf"))
fig.savefig(os.path.join(out, "alpha_curve.png"), dpi=300)
plt.close(fig)

# ---------- markdown ----------
md = []
sw = HL["swap_full_K2"]
ap = HL["add_prog_corrupted"]
ad = HL["add_dist3_corrupted"]
assert sw["matches"] and ap["matches"] and ad["matches"], "a section-A alpha does not follow its grid rule"
assert sw["alphas_meeting_rule"] == [2.0], "summary text assumes alpha = 2 is the only grid point meeting the swap rule"
s3 = sw["scales"]["3B"]
s32 = sw["scales"]["32B"]
others_ap = {s: ap["scales"][s] for s in NAMES[1:]}
at3 = [ap["scales"][s]["at_headline"][0] for s in NAMES]
d32 = ad["scales"]["32B"]
v_c, loc_c = where_max("swap_const", "prog", "max_le4")
v_r, loc_r = where_max("swap_rand", "prog", "max_le4")
v_n, loc_n = where_max("random", "prog", "max_le4")
v6c, loc6c = where_max("swap_const", "prog", "at6")
v6r, loc6r = where_max("swap_rand", "prog", "at6")
v6n, loc6n = where_max("random", "prog", "at6")


def locs_txt(locs):
    return "；".join(f"{s} {CTX_ZH[c]}" + (f" α={'、'.join(fa(a) for a in al)}" if al != [6.0] else "") + f"，不注入 {pc(nn)}%"
                     for s, c, al, nn in locs)


def am(e):                                   # alphas attaining a control's maximum
    return "所有 α" if e["argmax"] == e["alphas"] else ", ".join(fa(a) for a in e["argmax"])


def best_txt(e):
    return f"{pc(e['best'][0])}%（α={'、'.join(fa(a) for a in e['best_alphas'])}）"


def rule_note(key, e):
    lst, one = "、".join(fa(a) for a in e["alphas_meeting_rule"]), len(e["alphas_meeting_rule"]) == 1
    b3 = pc(e["scales"]["3B"]["best"][0])
    if key == "swap_full_K2":
        return f"四个规模都 ≥ 96% 的 α {'只有' if one else '有'} {lst}"
    if key == "add_prog_corrupted":
        return f"3B 的最高点 {b3}% {'只在' if one else '并列在'} α={lst}"
    return f"3B 在 α={lst} 都是最高值 {b3}%"


meds = [S0[s][c]["median"] for s in NAMES for c in CTXS]
tow = [S0[s][c]["n_toward_prog"] for s in NAMES for c in CTXS]
away = [S0[s][c]["n_toward_dist3"] for s in NAMES for c in CTXS]
ph = max(S0[s][c]["p_holm"] for s in NAMES for c in CTXS)
k2_big = [s for s in ("14B", "32B") if CELL[(s, "full_K2", "swap", 0.0)]["k_prog"] == 0 and S0[s]["full_K2"]["n_toward_prog"] == 100]
md.append("# 规则移植的剂量曲线（`p7/alpha_curve.py`，11/09）\n")
md.append(f"- 四个规模 × 3 种上下文 × 8 种干预（含不注入）× α 网格 {{0, 0.5, 1, 2, 3, 4, 6}}，一共 {N_CELLS} 格，每格 n = 100 题；答 progression（a+3d）和答 dist3（a）的比例都带 Wilson 95% 区间（第 4 节），附录图是 `alpha_curve.pdf` / `.png`。")
md.append(f"- 完整 K=2 的头内容替换，`stats_tables.md` 表 A 用 α=2。α=2 是四个规模都 ≥ 96% 的唯一网格点（{' / '.join(pc(sw['scales'][s]['at_headline'][0]) for s in NAMES)}%）："
          f"3B 在 α={'/'.join(fa(a) for a in s3['best_alphas'])} 最高（{pc(s3['best'][0])}%），α=3 降到 {pc(s3['by_alpha']['3'][0])}%；32B 在 α=1 是 {pc(s32['by_alpha']['1'][0])}%。")
best_others = "、".join(best_txt(others_ap[s]) for s in others_ap)
md.append(f"- 置灰 +prog 的 α=3 是 3B 最高的 α（{pc(ap['scales']['3B']['at_headline'][0])}%），这时四个规模是 {pc(min(at3))}–{pc(max(at3))}%；"
          f"7B、14B、32B 的最高点分别是 {best_others}。"
          f"置灰 +dist3 的 α=2 是 3B 第一次到最高（{pc(ad['scales']['3B']['best'][0])}%）的 α，这时 32B 是 {pc(d32['at_headline'][0])}%，α={fa(d32['best_alphas'][0])} 时 {pc(d32['best'][0])}%。")
md.append(f"- 对照在 α ≤ 4 内答 prog 的最高值：同组头→const {pc(v_c)}%（{locs_txt(loc_c)}），随机头→prog {pc(v_r)}%（{locs_txt(loc_r)}），"
          f"同范数随机方向 {pc(v_n)}%（{locs_txt(loc_n)}）。α=6 时三者最高是 {pc(v6c)}%（{locs_txt(loc6c)}）、{pc(v6r)}%（{locs_txt(loc6r)}）、{pc(v6n)}%（{locs_txt(loc6n)}）。")
md.append(f"- α=0（只换成 prog 均值，不外推）对不注入：12 个格子里 log(p_prog/p_dist3) 都往 progression 移，中位数 +{min(meds):.1f} 到 +{max(meds):.1f} nats，"
          f"每格 {min(tow)}–{max(tow)} 题变大、{min(away)}–{max(away)} 题变小（变小的最多 {-min(S0[s][c]['min'] for s in NAMES for c in CTXS):.3g} nats），Holm 后 p {fmt_p(ph)}。"
          + (f"{'、'.join(k2_big)} 在完整 K=2 上 α=0 时答 prog 的是 0%，但 100 题都往 prog 移了（中位数 {' / '.join(f'+{S0[s]['full_K2']['median']:.1f}' for s in k2_big)} nats），"
             f"α=1 时到 {' / '.join(pc(share(s, 'full_K2', 'swap', 1.0)) for s in k2_big)}%。" if k2_big else ""))
md.append("")
md.append("## 说明\n")
md.append(f"- 数据：`transplant2.py` 存的逐题结果，3B 在 `results/v2_transplant/`，其他规模在 `results/Qwen2.5-<规模>/v2_transplant/`。每个规模 100 道 Webb 题，"
          f"查询行是 (a+d, a+2d, ?)，dist3 的答案是 a，progression 的答案是 a+3d。3B、7B 各是一批题，14B 和 32B 是同一批（`items.json` 的矩阵哈希"
          f"{'相同' if same_items['14B=32B'] else '不同'}），所以规模之间只有 14B 和 32B 能逐题配对。"
          f"d = −2 / −1 / +1 / +2 的题数：{'；'.join(s + ' ' + ' / '.join(str(INP[s]['d_counts'].get(k, 0)) for k in ('-2', '-1', '1', '2')) for s in NAMES)}。")
md.append(f"- 每格的计数和 `transplant_summary.csv` 逐格核对过（{N_CELLS} 格全部一致）；`follow` 列和 top-1 token 逐行核对过。")
md.append("- “答 prog”指 top-1 token 是 a+3d，“答 dist3”指 top-1 是 a，其余算 other（别的数字或非数字）。比例的区间都是 Wilson 95%，和 `stats_analysis.py` 相同。")
md.append("- α 的含义：+prog / +dist3 / 差向量 / 随机方向是在最后一个 token 加 α 倍的向量，只跑了 α > 0，α=0 就是“不注入”那一行；"
          "头内容替换（swap）把 v_prog,d 和 v_dist3 的 top 头的并集在最后一个 token 的输出换成 prog 均值 + α ×（prog 均值 − dist3 均值）；同组头→const 用同一组头和 constant 的均值，随机头→prog 用同样个数的随机头和 prog 均值，公式相同；α=0 是直接换成均值、不外推，这三种都跑了 α=0。")
md.append("- 本文件只有第 1 节的“最佳 α − 表 A 的 α”和第 3 节做了检验，Holm 的范围写在各节里；其余是描述性的比例和区间。\n")

md.append("## 1. 表 A 的 α 在网格上的位置\n")
md.append("表 A 指 `stats_tables.md` 的 A 节。下表是每个规模在表 A 的 α 上的比例、在这一行网格上的最高比例和对应的 α（并列的都列出）。"
          "`plot_transplant.py` 把演示用的强度写死为 `A_D3, A_PR = 2.0, 3.0`，注释是“chosen from the summary: plateau of each curve”；"
          "早先的 v2 汇总表（3B）也标的是“最佳 α”。网格是 `transplant2.py` 的默认参数 `--alphas 0,0.5,1,2,3,4,6`，四个规模相同。\n")
md.append("| 表 A 的格子 | 表 A 的 α | 网格上的规则 | 按规则选出的 α | 说明 | " + " | ".join(f"{s}：表 A 的 α" for s in NAMES) + " | " + " | ".join(f"{s}：最高（α）" for s in NAMES) + " |")
md.append("|---|---|---|---|---|" + "---|" * (2 * len(NAMES)))
RULE_ZH = {"swap_full_K2": "四个规模都 ≥ 96% 的最小 α", "add_prog_corrupted": "3B 最高的 α", "add_dist3_corrupted": "3B 到达最高值的最小 α"}
CELL_ZH = {"swap_full_K2": "完整 K=2，头内容替换，答 prog", "add_prog_corrupted": "置灰，+prog，答 prog", "add_dist3_corrupted": "置灰，+dist3，答 dist3"}
for key, e in HL.items():
    md.append(f"| {CELL_ZH[key]} | {fa(e['alpha_section_A'])} | {RULE_ZH[key]} | {fa(e['alpha_by_rule'])} | {rule_note(key, e)} | "
              + " | ".join(ci(e["scales"][s]["at_headline"]) for s in NAMES) + " | "
              + " | ".join(f"{ci(e['scales'][s]['best'])}（{', '.join(fa(a) for a in e['scales'][s]['best_alphas'])}）" for s in NAMES) + " |")
md.append("")
md.append("完整 K=2 头内容替换：每个 α 上四个规模里最低的比例（规则看的就是这个数）：\n")
md.append("| α | " + " | ".join(fa(a) for a in sw["grid"]) + " |")
md.append("|---|" + "---|" * len(sw["grid"]))
md.append("| 四个规模里最低 | " + " | ".join(pc(v) + "%" for v in sw["min_over_scales_by_alpha"].values()) + " |")
md.append("| 最低的是 | " + " | ".join("、".join(s for s in NAMES if share(s, "full_K2", "swap", a) == sw["min_over_scales_by_alpha"][fa(a)]) for a in sw["grid"]) + " |")
md.append("")
md.append("最佳 α 对表 A 的 α（同一批题逐题配对；只列最佳 α 不含表 A 的 α 的格子；有并列时取最小的最佳 α）。"
          "最佳 α 是看了同一批题挑的，p 偏乐观，只作探索。差是百分点，区间是对题目 bootstrap 2000 次；p 是逐题差值的精确符号检验（0/1 数据即精确 McNemar），"
          "Holm 在每个模型内部、对该模型下表里的几行一起校正。\n")
md.append("| 表 A 的格子 | 规模 | 表 A 的 α → 最佳 α | 比例 | 差（百分点）[95% 区间] | 只在最佳 α 跟随 / 只在表 A 的 α 跟随 | p | p（Holm） |")
md.append("|---|---|---|---|---|---|---|---|")
for key, e in HL.items():
    for s in NAMES:
        c = e["scales"][s].get("best_minus_headline")
        if c:
            md.append(f"| {CELL_ZH[key]} | {s} | {fa(e['alpha_section_A'])} → {fa(c['alpha_best'])} | {pc(e['scales'][s]['at_headline'][0])}% → {pc(e['scales'][s]['best'][0])}% | "
                      f"{100 * c['diff']:+.0f} [{100 * c['ci'][0]:+.0f}, {100 * c['ci'][1]:+.0f}] | {c['n_best_only']} / {c['n_headline_only']} | {fmt_p(c['p_sign'])} | {fmt_p(c['p_holm'])} |")
md.append("")

md.append("## 2. 对照：α ≤ 4 内的最大值和 α = 6 的值\n")
md.append("答 prog 的比例。两个头替换对照的 α ≤ 4 是 0–4，随机方向是 0.5–4（它没有 α=0 的运行）。“最大（α）”括号里是取到最大值的 α，并列的都列出。"
          "表 A 用的 α：同组头→const、随机头→prog 在完整 K=2 的 α=2；随机方向在置灰的 α=3（对 +prog）和 α=2（对 +dist3，看答 dist3）。\n")
md.append("| 规模 | 上下文 | 不注入 | 同组头→const：最大（α） | α=6 | 随机头→prog：最大（α） | α=6 | 随机方向：最大（α） | α=6 |")
md.append("|---|---|---|---|---|---|---|---|---|")
for s in NAMES:
    for ctx in CTXS:
        cells = []
        for iv in CONTROLS:
            e = CT[(s, ctx, iv, "prog")]
            cells += [f"{ci(e['max_le4'])}（{am(e)}）", ci(e["at6"])]
        md.append(f"| {s} | {CTX_ZH[ctx]} | {ci(CT[(s, ctx, 'random', 'prog')]['none'])} | " + " | ".join(cells) + " |")
md.append("")
md.append("随机方向作为 +dist3 的对照（置灰，答 dist3 的比例）：\n")
md.append("| 规模 | 不注入 | 最大（α ≤ 4） | 表 A 的 α=2 | α=6 | +dist3 α=2 |")
md.append("|---|---|---|---|---|---|")
for s in NAMES:
    e = CT[(s, "corrupted", "random", "dist3")]
    md.append(f"| {s} | {ci(e['none'])} | {ci(e['max_le4'])}（{am(e)}） | {ci(w(s, 'corrupted', 'random', 2.0, 'dist3'))} | {ci(e['at6'])} | "
              f"{ci(w(s, 'corrupted', 'add_dist3', 2.0, 'dist3'))} |")
md.append("")

md.append("## 3. 头内容替换 α = 0 对不注入：逐题 log(p_prog / p_dist3) 的变化\n")
md.append("每题在同一种上下文里算 Δ = log(p_prog/p_dist3)[swap, α=0] − log(p_prog/p_dist3)[不注入]（nats，正数 = 往 progression 移）。"
          "p 是两个答案数字的全词表概率，log 比值就是两者的 logit 差。模型是 bf16，Δ 都落在 1/64 nats 的格点上（float32 舍入误差最大 "
          f"{max_grid_dev:.1e}），所以先取整到格点，两次 logit 差完全相同的题算“不变”。"
          "中位数的区间是对题目 bootstrap 2000 次；Wilcoxon 符号秩检验（双侧，“不变”的题按 scipy 默认去掉，和 `stats_analysis.py` 的 logit 差检验相同），"
          "Holm 在每个模型内部、对 3 种上下文的 3 个检验一起校正。最后三列是 log 比值本身的中位数、p_prog > p_dist3 的题数和答 prog 的比例。\n")
md.append("不注入那一行是和 4 种加性干预 × 6 个 α 一起按 25 条一批算的（`fvlib.predict_vecs`），swap 是一条一条算的（`fv.logits`）；"
          "bf16 下批次组成不同会带来小的数值差（`stats_tables.md` F5 在另一组运行里量到 log 概率最大差 0.244），所以另列了 |Δ| > 0.25 nats 的题数。"
          "|Δ| ≤ 0.25 的题只出现在 7B / 14B / 32B 的置灰上下文（"
          + "、".join(f"{s} {S0[s]['corrupted']['n_abs_le_0.25']} 题" for s in NAMES if S0[s]["corrupted"]["n_abs_le_0.25"]) + "）。\n")
assert all(S0[s][c]["n_abs_le_0.25"] == 0 for s in NAMES for c in CTXS if c != "corrupted" or s == "3B"), "text above lists the small-delta cells"
md.append("| 规模 | 上下文 | n | Δ 中位数 [95% 区间] | Δ 平均 | 往 prog 移 / 往 dist3 移 / 不变 | 只算 \\|Δ\\| > 0.25：往 prog / 往 dist3 | Wilcoxon p | p（Holm） | log 比值中位数：不注入 → α=0 | p_prog > p_dist3 的题：不注入 → α=0 | 答 prog：不注入 → α=0 |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
for s in NAMES:
    for ctx in CTXS:
        e = S0[s][ctx]
        md.append(f"| {s} | {CTX_ZH[ctx]} | {e['n']} | {e['median']:+.2f} [{e['ci'][0]:+.2f}, {e['ci'][1]:+.2f}] | {e['mean']:+.2f} | "
                  f"{e['n_toward_prog']} / {e['n_toward_dist3']} / {e['n_tie']} | {e['n_gt_0.25']} / {e['n_lt_-0.25']} | {e['p_wilcoxon']:.1e} | {fmt_p(e['p_holm'])} | "
                  f"{e['median_logratio_none']:+.2f} → {e['median_logratio_swap0']:+.2f} | {e['n_pprog_gt_pdist3_none']} → {e['n_pprog_gt_pdist3_swap0']} | "
                  f"{pc(share(s, ctx, 'none', 0.0))}% → {pc(share(s, ctx, 'swap', 0.0))}% |")
md.append("\nn = 100 时 Wilcoxon 用正态近似（scipy 的 method='auto'），10⁻¹⁷ 这一级的 p 只说明“非常小”，具体数值不可靠。\n")

md.append("## 4. 完整剂量表\n")
md.append("每格 n = 100。单元格是百分比和 Wilson 95% 区间。“不注入”就是加性干预（+prog、+dist3、差向量、随机方向）的 α=0。"
          "**粗体**是 `stats_tables.md` 表 A 用到的格子。答 prog 和答 dist3 之外的是 other（100 − 两者）。\n")
for ctx in CTXS:
    md.append(f"### {CTX_ZH[ctx]}（{ctx}）\n")
    md.append("| 干预 | α | " + " | ".join(f"{s} 答 prog" for s in NAMES) + " | " + " | ".join(f"{s} 答 dist3" for s in NAMES) + " |")
    md.append("|---|---|" + "---|" * (2 * len(NAMES)))
    for iv in IVS:
        for a in grid_of(iv):
            cells = []
            for col in ("prog", "dist3"):
                for s in NAMES:
                    x = ci(w(s, ctx, iv, a, col))
                    cells.append(f"**{x}**" if (ctx, iv, a, col) in TABLE_A else x)
            md.append(f"| {IV_ZH[iv]}（{iv}） | {fa(a)} | " + " | ".join(cells) + " |")
    md.append("")

md.append("## 附录图\n")
md.append("`alpha_curve.pdf` / `alpha_curve.png`（宽 5.5 in，字号 ≥ 7 pt）。三栏分别是置灰、完整 K=0、完整 K=2；横轴 α，最左边单独一格是不注入；"
          "纵轴是答 a+3d 的比例；颜色是规模（3B 浅 → 32B 深，和 `stats/crossing_bands.png` 同一组蓝色），实线圆点是头内容替换，"
          "虚线空心方块是同组头→const，虚线空心三角是随机头→prog，菱形是不注入。\n")
md.append("图注草稿（英文）：\n")
md.append("> Dose curves of the head swap on the 100 ambiguous items per scale. At alpha = 0 the last-token outputs of the union of the "
          "progression (same d) and dist3 heads are replaced by the progression means; at alpha > 0 they are moved further away from "
          "the dist3 means. y: share of items whose top-1 token is the progression answer a+3d. Solid lines: head swap; dashed lines: "
          "the same heads set to the constant-rule means (squares) and an equal number of random heads set to the progression means "
          "(triangles); diamonds: no intervention. n = 100 per point; Wilson 95% intervals are at most "
          f"±{100 * HALF:.1f} points and are listed in the appendix table.\n")
md.append("复现：`python -I p7/alpha_curve.py`（只读 `results/`，不需要模型）。")
open(os.path.join(out, "alpha_curve.md"), "w").write("\n".join(md) + "\n")

# ---------- json ----------
J = {"meta": {"script": "p7/alpha_curve.py", "date": "2026-11-09", "inputs": INP, "same_items": same_items,
              "grid": GRID, "n_cells": N_CELLS, "bootstrap": B, "rng_seed": 0, "wilson_z": Z,
              "definitions": {"follow": "top-1 token == a+3d -> prog, == a -> dist3, else other",
                              "share": "k/n with Wilson 95% interval [p, lo, hi]",
                              "alpha0_additive": "add_prog/add_dist3/diff/random have no alpha 0 run; alpha 0 = the 'none' row",
                              "delta_logratio": "log(p_prog/p_dist3)[swap, alpha 0] - same for none, nats, rounded to the 1/64 grid",
                              "holm_families": {"swap_alpha0": "per model, 3 Wilcoxon tests (one per context)",
                                                "best_minus_headline": "per model, its best-vs-headline comparisons (exploratory)"}},
              "checks": {"summary_csv_equal": True, "follow_column_equal": True, "max_dev_from_1_64_grid": max_grid_dev}},
     "cells": rows,
     "swap_alpha0_vs_none": S0,
     "headline_alphas": HL,
     "controls": {f"{s}|{c}|{iv}|{col}": e for (s, c, iv, col), e in CT.items()},
     "summary_controls": {"swap_const_prog_max_le4": [v_c, loc_c], "swap_rand_prog_max_le4": [v_r, loc_r],
                          "random_prog_max_le4": [v_n, loc_n], "swap_const_prog_at6": [v6c, loc6c],
                          "swap_rand_prog_at6": [v6r, loc6r], "random_prog_at6": [v6n, loc6n]}}


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


json.dump(clean(J), open(os.path.join(out, "alpha_curve.json"), "w"), indent=1, ensure_ascii=False)
print(open(os.path.join(out, "alpha_curve.md")).read())
