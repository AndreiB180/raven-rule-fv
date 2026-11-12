"""Statistics for the 02 results (10/26): python stats_analysis.py <results dir> <out dir>

Uses only files already copied back (no model, no server):
  per item  v2_transplant/transplant_items.csv, v2_transplant/voe_a2.json, v2_position_patch/patch.npz
  summaries v1_K2/recovery.csv, v2_prog_succ/cross.csv, k_sweep/k_sweep.csv, ../../01_antonym_FV/results/agg
Methods
  proportions   Wilson 95% interval
  paired        same items under two interventions: exact McNemar (binomial on discordant pairs),
                Holm correction within each model's family of tests
  unpaired      difference of two proportions: Newcombe hybrid-score 95% interval. Used for the
                summary-only tables, whose two arms were measured on the same items; treating them as
                independent ignores that pairing (stats_eval.py re-runs these per item on held-out items).
  curves        nonparametric bootstrap over items (2000 resamples), 2.5 / 97.5 percentiles
Section F (11/08) reads srvA_1108/Qwen2.5-<size>/stats_eval/items.csv.gz (stats_eval.py on srvA: held-out items,
log P of the ten digits per item and condition) and redoes the specificity and cross-injection comparisons per
item: paired accuracy differences (exact sign test = exact McNemar for 0/1 pairs) and paired logit differences
(answer logit minus the largest other digit logit; Wilcoxon signed-rank), bootstrap CIs over items, Holm per model.
Also writes heldout_acc.csv (every condition's accuracy with Wilson CI and mean logit difference).
F4 (11/09) splits the mixed-d progression comparison by d = +-1 / +-2 and reweights it to the original test split's
mix (rebuilt from rule_fv.py's seed with rpm_gen, no model).
11/09 (P3): models of other families listed in EXTRA (Llama-3.1-8B, results in srvA_1108/<run>/) get a last row in every
per-model table once their run is complete; their bootstrap draws are rolled back (iter_models), so the Qwen numbers
stay exactly as before.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

root, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
SIZES = [("3B", "."), ("7B", "Qwen2.5-7B"), ("14B", "Qwen2.5-14B"), ("32B", "Qwen2.5-32B")]
# 11/09 (P3): other model families. All their results sit in srvA_1108/<run>/ (there is no srv0 copy); a model is added
# only once its whole first-stage suite is back (k_sweep is the last step of run_family.sh).
EXTRA = {"Llama-8B": "Meta-Llama-3.1-8B"}
for _n, _run in EXTRA.items():
    if os.path.exists(os.path.join(root, "srvA_1108", _run, "k_sweep", "k_sweep.csv")):
        SIZES.append((_n, f"srvA_1108/{_run}"))
Z = 1.959963984540054
rng = np.random.default_rng(0)
B = 2000


def iter_models(items):
    """Per-model loops over SIZES (name, sub) or model names. Random draws made while an EXTRA model is processed are
    rolled back afterwards, so adding a model family never changes the bootstrap draws (and numbers) of the Qwen sizes."""
    for it in items:
        name = it[0] if isinstance(it, tuple) else it
        st = rng.bit_generator.state if name in EXTRA else None
        yield it
        if st is not None:
            rng.bit_generator.state = st


def iter_sizes():
    return iter_models(SIZES)


def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    den = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / den
    h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def newcombe(k1, n1, k2, n2):
    p1, l1, u1 = wilson(k1, n1)
    p2, l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def mcnemar(a, b):
    """a, b: boolean arrays on the same items. Returns discordant counts and exact two-sided p."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return n10, n01, p


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def fmt_ci(p, l, u, pct=True):
    f = (lambda x: f"{100 * x:.0f}%") if pct else (lambda x: f"{x:.2f}")
    return f"{f(p)} [{f(l)}, {f(u)}]"


def fmt_p(p):
    return "< 0.001" if p < 1e-3 else f"{p:.3f}"


md, J = [], {}

# ---------- A. rule transplant (paired, per item) ----------
md.append("## A. 规则移植（Webb 题，每个规模 100 题，逐题配对）\n")
md.append("比例都是“答 progression 的答案 a+3d”的题所占比例，[ ] 内是 Wilson 95% 区间。p 值是 McNemar 精确检验，在每个模型内部的 6 个检验上做了 Holm 校正。\n")
md.append("| 规模 | 置灰 +prog α=3 | 置灰 随机方向 α=3 | p | 完整 K=2 头内容替换 α=2 | 同组头→const α=2 | p | 随机头→prog α=2 | p | 置灰 +dist3 α=2 答 dist3 | 置灰 随机方向 α=2 答 dist3 | p | 完整 K=2 头内容替换 α=0.5 | K=0 头内容替换 α=0.5 | p（K=2 vs K=0） |")
md.append("|---|" + "---|" * 15)
for name, sub in iter_sizes():
    t = pd.read_csv(os.path.join(root, sub, "v2_transplant", "transplant_items.csv"))
    piv = lambda ctx, iv, a, col="follow": t[(t.context == ctx) & (t.intervention == iv) & (t.alpha == a)].set_index("item")[col]
    def flag(ctx, iv, a, rule="prog"):
        return (piv(ctx, iv, a) == rule).sort_index()
    pairs = [
        ("greyed prog vs random", flag("corrupted", "add_prog", 3.0), flag("corrupted", "random", 3.0)),
        ("K2 swap vs swap_const", flag("full_K2", "swap", 2.0), flag("full_K2", "swap_const", 2.0)),
        ("K2 swap vs swap_rand", flag("full_K2", "swap", 2.0), flag("full_K2", "swap_rand", 2.0)),
        ("greyed dist3 vs random", flag("corrupted", "add_dist3", 2.0, "dist3"), flag("corrupted", "random", 2.0, "dist3")),
        ("K2 vs K0 swap a=0.5", flag("full_K2", "swap", 0.5), flag("full_K0", "swap", 0.5)),
        ("K2 swap a=2 vs a=0.5", flag("full_K2", "swap", 2.0), flag("full_K2", "swap", 0.5)),
    ]
    res = [(lab, a, b, *mcnemar(a.values, b.values)) for lab, a, b in pairs]
    adj = holm([r[-1] for r in res])
    J[f"transplant_{name}"] = {lab: {"a": wilson(a.sum(), len(a)), "b": wilson(b.sum(), len(b)), "n10": n10, "n01": n01,
                                     "p_exact": p, "p_holm": float(q)} for (lab, a, b, n10, n01, p), q in zip(res, adj)}
    c = lambda s: fmt_ci(*wilson(int(s.sum()), len(s)))
    r0, r1, r2, r3, r4 = res[0], res[1], res[2], res[3], res[4]
    md.append(f"| {name} | {c(r0[1])} | {c(r0[2])} | {fmt_p(adj[0])} | {c(r1[1])} | {c(r1[2])} | {fmt_p(adj[1])} | {c(r2[2])} | {fmt_p(adj[2])} | "
              f"{c(r3[1])} | {c(r3[2])} | {fmt_p(adj[3])} | {c(r4[1])} | {c(r4[2])} | {fmt_p(adj[4])} |")
md.append("")

# ---------- B. Rule-VoE (paired) ----------
md.append("## B. Rule-VoE（头内容替换 α=2，同一批 100 题）\n")
md.append("“翻转”指：不干预时填 a+3d 比填 a 更意外，干预后反过来。惊讶度是 bits 的中位数，[ ] 内是 bootstrap 95% 区间。\n")
md.append("| 规模 | 不干预：a+3d 更意外 | 干预后：a+3d 更意外 | McNemar p | 不干预 填 a / 填 a+3d | 干预后 填 a / 填 a+3d |")
md.append("|---|---|---|---|---|---|")
for name, sub in iter_sizes():
    v = json.load(open(os.path.join(root, sub, "v2_transplant", "voe_a2.json")))["items"]
    s0 = np.array([i["final"]["none"]["prog"] > i["final"]["none"]["dist3"] for i in v])
    s1 = np.array([i["final"]["swap_prog"]["prog"] > i["final"]["swap_prog"]["dist3"] for i in v])
    n10, n01, p = mcnemar(s0, s1)
    def med(arr):
        arr = np.asarray(arr)
        bs = np.median(rng.choice(arr, (B, len(arr))), 1)
        return f"{np.median(arr):.1f} [{np.percentile(bs, 2.5):.1f}, {np.percentile(bs, 97.5):.1f}]"
    md.append(f"| {name} | {fmt_ci(*wilson(s0.sum(), len(s0)))} | {fmt_ci(*wilson(s1.sum(), len(s1)))} | {fmt_p(p)} | "
              f"{med([i['final']['none']['dist3'] for i in v])} / {med([i['final']['none']['prog'] for i in v])} | "
              f"{med([i['final']['swap_prog']['dist3'] for i in v])} / {med([i['final']['swap_prog']['prog'] for i in v])} |")
    J[f"voe_{name}"] = {"before": wilson(s0.sum(), len(s0)), "after": wilson(s1.sum(), len(s1)), "p": p}
md.append("")

# ---------- C. position patching (bootstrap over items) ----------
md.append("## C. 规则存在哪里：最后一个 token 恢复率过 0.5 的层（每条规则 40 题，bootstrap 95% 区间）\n")
md.append("| 规模（层数） | const | prog | dist3 | copy |")
md.append("|---|---|---|---|---|")
curves = {}
for name, sub in iter_sizes():
    Zf = np.load(os.path.join(root, sub, "v2_position_patch", "patch.npz"))
    gr = [str(x) for x in Zf["groups"]]
    cells = []
    for r in ("constant", "progression", "distribute_three", "copy"):
        PG, pc, pr = Zf[f"{r}__PG"], Zf[f"{r}__p_clean"], Zf[f"{r}__p_cor"]
        Lr = PG.shape[1]
        fi, li = gr.index("final_token"), gr.index("labels+row_ends")
        def cross(idx):
            R = (PG[idx].mean(0) - pr[idx].mean()) / (pc[idx].mean() - pr[idx].mean())
            f = R[:, fi]
            return (int(np.argmax(f >= 0.5)) if (f >= 0.5).any() else Lr), R[:, fi], R[:, li]
        x0, f0, l0 = cross(np.arange(len(pc)))
        bs = np.array([cross(rng.integers(0, len(pc), len(pc)))[0] for _ in range(B)])
        boot_f = np.array([cross(rng.integers(0, len(pc), len(pc)))[1] for _ in range(300)])
        curves[(name, r)] = (f0, np.percentile(boot_f, 2.5, 0), np.percentile(boot_f, 97.5, 0), l0)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        cells.append(f"{x0} [{lo:.0f}, {hi:.0f}]（{x0 / Lr:.2f}）")
        J[f"crossing_{name}_{r}"] = {"layer": x0, "ci": [float(lo), float(hi)], "L": Lr}
    md.append(f"| {name}（{Lr}） | " + " | ".join(cells) + " |")
md.append("\n括号里是相对深度。区间窄说明这一层在题目之间很稳定。\n")

# ---------- D. summary-only tables (Wilson + Newcombe, unpaired approximation) ----------
md.append("## D. 只有汇总数的表（近似：配对的两组按独立样本算，区间偏保守）\n")
md.append("### D1. 规则向量的恢复（打乱上下文，k=10）\n")
md.append("| 规模 | 规则 | n | 不注入 | 自己的向量 | 其他向量里最高的（是哪个） | 自己 − 最高的其他 | 自己 − 随机头 |")
md.append("|---|---|---|---|---|---|---|---|")
for name, sub in iter_sizes():
    rec = pd.read_csv(os.path.join(root, sub, "v1_K2", "recovery.csv"))
    rec = rec[rec.context == "corrupted"]
    for r in ("constant", "distribute_three", "progression"):
        g = rec[rec.target_rule == r].set_index("vector")
        if f"fv:{r}" not in g.index:
            continue
        n = int(g.n.iloc[0])
        k = lambda v: int(round(g.loc[v, "acc"] * n))
        others = [v for v in g.index if (v.startswith("fv:") and v not in (f"fv:{r}", "fv:copy")) or v == "ctrl:mean_of_rules"]
        best = max(others, key=lambda v: g.loc[v, "acc"])
        rnd = np.mean([g.loc[v, "acc"] for v in g.index if v.startswith("ctrl:random")])
        d1 = newcombe(k(f"fv:{r}"), n, k(best), n)
        d2 = newcombe(k(f"fv:{r}"), n, int(round(rnd * n)), n)
        md.append(f"| {name} | {r} | {n} | {fmt_ci(*wilson(k('none'), n))} | {fmt_ci(*wilson(k(f'fv:{r}'), n))} | "
                  f"{fmt_ci(*wilson(k(best), n))}（{best.replace('fv:', '').replace('ctrl:', '')}） | "
                  f"{100 * d1[0]:+.0f} [{100 * d1[1]:+.0f}, {100 * d1[2]:+.0f}] | {100 * d2[0]:+.0f} [{100 * d2[1]:+.0f}, {100 * d2[2]:+.0f}] |")
md.append("")
md.append("### D2. progression：按 d 的向量 vs 混合 d 的向量；+k 互换（α=3，每格约 120 题，4 个 d 合并）\n")
md.append("| 规模 | 不注入 | 同 d 的 v_prog | 混合 d 的 v_prog | 差 | v_prog,d → +k（k 相同） | v_prog,d → +k（k 不同） | 差 |")
md.append("|---|---|---|---|---|---|---|---|")
DS = ["-2", "-1", "+1", "+2"]
for name, sub in iter_sizes():
    c = pd.read_csv(os.path.join(root, sub, "v2_prog_succ", "cross.csv"))
    c = c[c.alpha == 3.0]
    cnt = lambda pairs: (int(round(sum(c[(c.vector == v) & (c.target == t)].acc.iloc[0] * c[(c.vector == v) & (c.target == t)].n.iloc[0] for v, t in pairs))),
                         int(sum(c[(c.vector == v) & (c.target == t)].n.iloc[0] for v, t in pairs)))
    k0, n0 = cnt([("none", f"prog:{d}") for d in DS])
    k1, n1 = cnt([(f"prog:{d}", f"prog:{d}") for d in DS])
    k2, n2 = cnt([("prog:pooled", f"prog:{d}") for d in DS])
    k3, n3 = cnt([(f"prog:{d}", f"plus:{d}") for d in DS])
    k4, n4 = cnt([(f"prog:{d}", f"plus:{e}") for d in DS for e in DS if d != e])
    a, b = newcombe(k1, n1, k2, n2), newcombe(k3, n3, k4, n4)
    md.append(f"| {name} | {fmt_ci(*wilson(k0, n0))} | {fmt_ci(*wilson(k1, n1))} | {fmt_ci(*wilson(k2, n2))} | {100 * a[0]:+.0f} [{100 * a[1]:+.0f}, {100 * a[2]:+.0f}] | "
              f"{fmt_ci(*wilson(k3, n3))} | {fmt_ci(*wilson(k4, n4))} | {100 * b[0]:+.0f} [{100 * b[1]:+.0f}, {100 * b[2]:+.0f}] |")
md.append("")
md.append("### D3. k 扫描：constant 的恢复率（每格 150 题）\n")
md.append("| 规模 | k=5 | k=10 | k=20 | k=40 | k=80 | 随机头 k=80 |")
md.append("|---|---|---|---|---|---|---|")
for name, sub in iter_sizes():
    kk = pd.read_csv(os.path.join(root, sub, "k_sweep", "k_sweep.csv"))
    g = kk[kk.rule == "constant"].set_index("k")
    n = int(g.n_test.iloc[0])
    md.append(f"| {name} | " + " | ".join(fmt_ci(*wilson(int(round(g.loc[x, 'test_fv'] * n)), n)) for x in (5, 10, 20, 40, 80)) +
              f" | {fmt_ci(*wilson(int(round(g.loc[80, 'test_random'] * n)), n))} |")
md.append("")
# D4 (11/09): 32B constant with heads ranked by exact CIE (exact_cie_check.py on srvA) instead of AtP. Same k_sweep.py,
# seed and filter, so the same 150 test items; only summaries were saved, so the interval treats the arms as independent.
ex_f = os.path.join(root, "srvA_1108", "Qwen2.5-32B", "exact_cie_constant", "k_sweep", "k_sweep.csv")
if os.path.exists(ex_f):
    ex = pd.read_csv(ex_f).set_index("k")
    at = pd.read_csv(os.path.join(root, "Qwen2.5-32B", "k_sweep", "k_sweep.csv"))
    at = at[at.rule == "constant"].set_index("k")
    ev = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(ex_f)), "exact_vs_atp.csv")).iloc[0]
    md.append("### D4. 32B constant：按精确 CIE 选头 vs 按 AtP 选头（k 扫描，同一批 150 题）\n")
    md.append(f"精确 CIE 用 AtP 那 50 个打乱提示逐头算（`srvA_1108/Qwen2.5-32B/exact_cie_constant/`）。头图相关 r = {ev.r_atp_vs_exact:.2f}；"
              f"前 k 个头的重合比例 k=10 / 20 / 40 / 80：{ev.top10_overlap:.2f} / {ev.top20_overlap:.2f} / {ev.top40_overlap:.2f} / {ev.top80_overlap:.2f}。"
              "差值用 Newcombe 区间，两组按独立样本算（两组其实是同一批题，区间偏宽）。\n")
    md.append("| k | 精确 CIE 选头 | AtP 选头 | 差（百分点）[95% 区间] | 注入层（精确 / AtP） |")
    md.append("|---|---|---|---|---|")
    for x in ex.index:
        n = int(ex.loc[x, "n_test"])
        ke, ka = int(round(ex.loc[x, "test_fv"] * n)), int(round(at.loc[x, "test_fv"] * n))
        dd = newcombe(ke, n, ka, n)
        md.append(f"| {x} | {fmt_ci(*wilson(ke, n))}（{ke}/{n}） | {fmt_ci(*wilson(ka, n))}（{ka}/{n}） | "
                  f"{100 * dd[0]:+.0f} [{100 * dd[1]:+.0f}, {100 * dd[2]:+.0f}] | {ex.loc[x, 'layer']} / {at.loc[x, 'layer']} |")
    md.append("")

# ---------- E. antonym reproduction (3 seeds) ----------
ag = pd.read_csv(os.path.join(root, "..", "..", "01_antonym_FV", "results", "agg", "results_by_seed.csv"))
md.append("## E. antonym FV 复现（Qwen2.5-3B，3 个种子，t 分布 95% 区间）\n")
md.append("| k | 零样本：无 FV | 零样本：+FV | 打乱 10-shot：+FV |")
md.append("|---|---|---|---|")
for k, g in ag.groupby("k"):
    def tci(x):
        x = np.asarray(x, float)
        m, s = x.mean(), x.std(ddof=1)
        h = stats.t.ppf(0.975, len(x) - 1) * s / np.sqrt(len(x))
        return f"{100 * m:.1f}% [{100 * (m - h):.1f}, {100 * (m + h):.1f}]"
    md.append(f"| {k} | {tci(g.zs_base)} | {tci(g.zs_fv)} | {tci(g.shuf_fv)} |")
md.append("")

# ---------- F. held-out re-evaluation, item level (stats_eval.py on srvA, 11/08) ----------
# items.csv.gz: one row per item x condition with log P of the ten digits. Only items the model answers correctly in
# full context are used (as in the original runs). Per item: correct = top-1 token is the answer digit;
# margin = log P(answer) - max log P(other digit) = logit of the answer minus the strongest other digit (nats).
SRVA = os.path.join(root, "srvA_1108")
LPS = [f"lp{d}" for d in range(10)]
DS_ = ["-2", "-1", "+1", "+2"]


def load_items(name, sub="stats_eval"):
    f = os.path.join(SRVA, EXTRA.get(name, f"Qwen2.5-{name}"), sub, "items.csv.gz")
    if not os.path.exists(f):
        return None
    df = pd.read_csv(f, dtype={"matrix": str})
    lp, ans = df[LPS].to_numpy(), df.answer.to_numpy().astype(int)
    i = np.arange(len(df))
    oth = lp.copy()
    oth[i, ans] = -np.inf
    df["margin"] = lp[i, ans] - oth.max(1)
    df["correct"] = df.top_is_digit.astype(bool) & (lp.argmax(1) == ans)
    return df


def item_table(df, task, target, alpha):
    """(correct, margin, seen_as_shot) as items x conditions, items solved in full context only."""
    d = df[(df.task == task) & (df.target == target) & (df.alpha == alpha) & df.full_correct.astype(bool)]
    C = d.pivot(index="item", columns="cond", values="correct").astype(float)
    M = d.pivot(index="item", columns="cond", values="margin")
    S = d.groupby("item").seen_as_shot.first().astype(bool)
    return C, M, S


def boot_mean(x):
    x = np.asarray(x, float)
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def pair_acc(a, b):
    """Paired accuracy difference a - b over items: bootstrap 95% CI; exact sign test on the per-item
    differences (identical to the exact McNemar test when a and b are 0/1)."""
    dlt = np.asarray(a, float) - np.asarray(b, float)
    m, lo, hi = boot_mean(dlt)
    pos, neg = int((dlt > 0).sum()), int((dlt < 0).sum())
    p = stats.binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0
    return m, lo, hi, p


def pair_margin(a, b):
    """Paired difference of logit margins a - b: mean, bootstrap 95% CI, Wilcoxon signed-rank p."""
    dlt = np.asarray(a, float) - np.asarray(b, float)
    m, lo, hi = boot_mean(dlt)
    p = stats.wilcoxon(dlt).pvalue if np.any(dlt != 0) else 1.0
    return m, lo, hi, p


def fmt_d(t, pct=True):
    f = (lambda x: f"{100 * x:+.0f}") if pct else (lambda x: f"{x:+.2f}")
    return f"{f(t[0])} [{f(t[1])}, {f(t[2])}]"


acc_rows, F, have = [], {}, []
for name, _ in iter_sizes():
    df = load_items(name)
    if df is None:
        continue
    have.append(name)
    # every accuracy, for reference
    for (task, target, alpha, cond), g in df[df.full_correct.astype(bool) | (df.cond == "clean_full")].groupby(["task", "target", "alpha", "cond"]):
        if cond == "clean_full":
            g = df[(df.task == task) & (df.target == target) & (df.cond == "clean_full")]
        k, n = int(g.correct.sum()), len(g)
        p_, lo, hi = wilson(k, n)
        acc_rows.append({"model": name, "task": task, "target": target, "alpha": alpha, "cond": cond, "n": n, "acc": p_,
                         "lo": lo, "hi": hi, "margin_mean": g.margin.mean(), "n_seen_as_shot": int(g.seen_as_shot.sum())})
    F[name] = {"v1": {}, "v2": {}}
    for r in ("constant", "distribute_three", "progression"):
        C, M, S = item_table(df, "v1", r, 1.0)
        if f"fv:{r}" not in C:
            continue
        others = [c for c in C.columns if (c.startswith("fv:") and c not in (f"fv:{r}", "fv:copy")) or c == "ctrl:mean_of_rules"]
        best = max(others, key=lambda c: C[c].mean())
        rnd = [c for c in C.columns if c.startswith("random")]
        own_c, own_m = C[f"fv:{r}"], M[f"fv:{r}"]
        e = {"n": len(C), "n_seen": int(S.sum()), "none": wilson(int(C["none"].sum()), len(C)),
             "own": wilson(int(own_c.sum()), len(C)), "best_other": best, "best": wilson(int(C[best].sum()), len(C)),
             "random": float(C[rnd].mean(1).mean()), "shared": float(C[f"shared:{r}"].mean()) if f"shared:{r}" in C else np.nan,
             "acc_vs_best": pair_acc(own_c, C[best]), "lgt_vs_best": pair_margin(own_m, M[best]),
             "acc_vs_rand": pair_acc(own_c, C[rnd].mean(1)), "lgt_vs_rand": pair_margin(own_m, M[rnd].mean(1))}
        keep = ~S.reindex(C.index).values                   # stricter subset: matrix never shown as an extraction shot
        if keep.sum() >= 10:
            e["strict"] = {"n": int(keep.sum()), "own": float(own_c[keep].mean()), "best": float(C[best][keep].mean()),
                           "acc_vs_best": pair_acc(own_c[keep], C[best][keep])}
        if r == "progression":                               # held-out progression items are mostly d = +-1: split by d
            dd = df[(df.task == "v1") & (df.target == r) & (df.cond == "none")].set_index("item").matrix
            dd = dd.reindex(C.index).map(lambda m: int(m[1]) - int(m[0]))
            e["by_d"] = {int(d): {"n": int((dd == d).sum()), "none": float(C["none"][dd == d].mean()),
                                  "own": float(own_c[dd == d].mean()), "best": float(C[best][dd == d].mean()),
                                  "random": float(C[rnd][dd == d].mean(1).mean())} for d in (-2, -1, 1, 2)}
        F[name]["v1"][r] = e
    # progression by d (alpha = 3), pooled over d; +k interchange
    own, pool, none_, mo, mp, nd = [], [], [], [], [], {}
    for d in DS_:
        C, M, S = item_table(df, "v2", f"prog:{d}", 3.0)
        nd[d] = len(C)
        if len(C):
            own.append(C[f"prog:{d}"]), pool.append(C["prog:pooled"]), none_.append(C["none"])
            mo.append(M[f"prog:{d}"]), mp.append(M["prog:pooled"])
    own, pool, none_, mo, mp = (pd.concat(x) for x in (own, pool, none_, mo, mp))
    same, diff, ms, mdf, nk = [], [], [], [], {}
    for k in DS_:
        C, M, _ = item_table(df, "v2", f"plus:{k}", 3.0)
        nk[k] = len(C)
        o = [f"prog:{j}" for j in DS_ if j != k]
        same.append(C[f"prog:{k}"]), diff.append(C[o].mean(1)), ms.append(M[f"prog:{k}"]), mdf.append(M[o].mean(1))
    same, diff, ms, mdf = (pd.concat(x) for x in (same, diff, ms, mdf))
    F[name]["v2"] = {"n_prog_by_d": nd, "n_plus_by_k": nk, "none": float(none_.mean()), "own": float(own.mean()), "pooled": float(pool.mean()),
                     "acc_own_vs_pooled": pair_acc(own, pool), "lgt_own_vs_pooled": pair_margin(mo, mp),
                     "same": float(same.mean()), "diff": float(diff.mean()),
                     "acc_same_vs_diff": pair_acc(same, diff), "lgt_same_vs_diff": pair_margin(ms, mdf)}
    # Holm over this model's family of held-out tests
    keys = [(r, t) for r in F[name]["v1"] for t in ("acc_vs_best", "lgt_vs_best", "acc_vs_rand", "lgt_vs_rand")] + \
           [("v2", t) for t in ("acc_own_vs_pooled", "lgt_own_vs_pooled", "acc_same_vs_diff", "lgt_same_vs_diff")]
    ps = [F[name]["v1"][r][t][3] if r != "v2" else F[name]["v2"][t][3] for r, t in keys]
    for (r, t), q in zip(keys, holm(ps)):
        (F[name]["v2"] if r == "v2" else F[name]["v1"][r])[t + "_holm"] = float(q)

if have:
    pd.DataFrame(acc_rows).to_csv(os.path.join(out, "heldout_acc.csv"), index=False)
    md.append("## F. 留出重测（`stats_eval.py`，srvA，逐题配对）\n")
    md.append("测试题都不在提取和选层用过的 train / valid 里；向量、头和注入层是 srvA 上按原种子、原参数重新提取的。"
              "n 是模型在完整上下文里答对的留出题数（和原来的筛法一样）。"
              "准确率差的 p 是逐题差值的精确符号检验（两边都是 0/1 时就是精确 McNemar），logit 差的 p 是 Wilcoxon 符号秩检验，"
              "区间是对题目 bootstrap 2000 次；每个模型内部这一节的 16 个检验一起做 Holm 校正，表里是校正后的 p。"
              "logit 差 = 答案数字的 logit 减去其余 9 个数字里最大的 logit（nats）。\n")
    md.append("### F1. 规则向量的恢复和特异性（打乱上下文，k=10，α=1）\n")
    md.append("“其他向量里最高的”是在同一批留出题上挑的（其他规则的向量和各规则均值，不含 copy），对“自己的向量更好”这个结论是偏保守的。\n")
    md.append("| 规模 | 规则 | n | 不注入 | 自己的向量 | 其他向量里最高的（是哪个） | 随机头 | 自己 − 最高的其他：准确率（百分点） | p | logit 差 | p | 自己 − 随机头：准确率 | p | logit 差 | p |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name in have:
        for r, e in F[name]["v1"].items():
            md.append(f"| {name} | {r} | {e['n']} | {fmt_ci(*e['none'])} | {fmt_ci(*e['own'])} | {fmt_ci(*e['best'])}（{e['best_other'].replace('fv:', '').replace('ctrl:', '')}） | "
                      f"{100 * e['random']:.0f}% | {fmt_d(e['acc_vs_best'])} | {fmt_p(e['acc_vs_best_holm'])} | {fmt_d(e['lgt_vs_best'], False)} | {fmt_p(e['lgt_vs_best_holm'])} | "
                      f"{fmt_d(e['acc_vs_rand'])} | {fmt_p(e['acc_vs_rand_holm'])} | {fmt_d(e['lgt_vs_rand'], False)} | {fmt_p(e['lgt_vs_rand_holm'])} |")
    md.append("")
    md.append("v1 的 progression（混合 d 的向量）按 d 拆开。原测试集里 4 个 d 大致各占四分之一，留出题里 d=±2 只剩很少：\n")
    md.append("| 规模 | d | n | 不注入 | 自己的向量 | 上表那个“其他最高” | 随机头 |")
    md.append("|---|---|---|---|---|---|---|")
    for name in have:
        e = F[name]["v1"].get("progression")
        if e and "by_d" in e:
            for d, b in e["by_d"].items():
                md.append(f"| {name} | {d:+d} | {b['n']} | {100 * b['none']:.0f}% | {100 * b['own']:.0f}% | {100 * b['best']:.0f}% | {100 * b['random']:.0f}% |")
    md.append("")
    md.append("更严的子集（再去掉在提取提示里当过示例矩阵的题）：\n")
    md.append("| 规模 | 规则 | n | 自己的向量 | 其他向量里最高的 | 差（百分点）[95% 区间] | p（未校正） |")
    md.append("|---|---|---|---|---|---|---|")
    for name in have:
        for r, e in F[name]["v1"].items():
            if "strict" in e:
                s = e["strict"]
                md.append(f"| {name} | {r} | {s['n']} | {100 * s['own']:.0f}% | {100 * s['best']:.0f}% | {fmt_d(s['acc_vs_best'])} | {fmt_p(s['acc_vs_best'][3])} |")
    md.append("")
    md.append("### F2. progression：按 d 的向量 vs 混合 d 的向量；v_prog,d 注入 +k 任务（α=3）\n")
    md.append("progression 的题按 4 个 d 合并。d=±2 的矩阵一共只有约 60 个，原来的 train / valid 已经用掉 57–59 个，所以留出题几乎都是 d=±1，n 后面括号里是 d = −2 / −1 / +1 / +2 的题数。"
              "+k 任务每题比较“k 相同的 v_prog,d”和“另外三个 v_prog,d 的平均”。\n")
    md.append("| 规模 | n（按 d） | 不注入 | 同 d 的 v_prog | 混合 d 的 v_prog | 差：准确率 | p | logit 差 | p | n（+k） | → +k，k 相同 | k 不同 | 差：准确率 | p | logit 差 | p |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name in have:
        v = F[name]["v2"]
        md.append(f"| {name} | {sum(v['n_prog_by_d'].values())}（{' / '.join(str(v['n_prog_by_d'][d]) for d in DS_)}） | {100 * v['none']:.0f}% | {100 * v['own']:.0f}% | {100 * v['pooled']:.0f}% | "
                  f"{fmt_d(v['acc_own_vs_pooled'])} | {fmt_p(v['acc_own_vs_pooled_holm'])} | {fmt_d(v['lgt_own_vs_pooled'], False)} | {fmt_p(v['lgt_own_vs_pooled_holm'])} | "
                  f"{sum(v['n_plus_by_k'].values())} | {100 * v['same']:.0f}% | {100 * v['diff']:.0f}% | {fmt_d(v['acc_same_vs_diff'])} | {fmt_p(v['acc_same_vs_diff_holm'])} | "
                  f"{fmt_d(v['lgt_same_vs_diff'], False)} | {fmt_p(v['lgt_same_vs_diff_holm'])} |")
    md.append("")
    # old (overlapping test sets, summary numbers) vs held-out
    md.append("### F3. 和原测试集（有重复）的对比\n")
    md.append("“原”是 srv0 上原测试集的汇总数（D1、D2 用的那批），“留”是本节的留出题。\n")
    md.append("| 规模 | dist3 自己（原 → 留） | dist3 其他最高 | const 自己 | const 其他最高 | prog 混合 d（v1） | 同 d 的 v_prog（α=3） | 混合 d 的 v_prog（α=3） | → +k 相同 | → +k 不同 |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for name, sub in iter_sizes():
        if name not in have:
            continue
        rec = pd.read_csv(os.path.join(root, sub, "v1_K2", "recovery.csv"))
        rec = rec[rec.context == "corrupted"]
        c = pd.read_csv(os.path.join(root, sub, "v2_prog_succ", "cross.csv"))
        c = c[c.alpha == 3.0]
        def old_best(r):
            g = rec[rec.target_rule == r].set_index("vector")
            others = [v for v in g.index if (v.startswith("fv:") and v not in (f"fv:{r}", "fv:copy")) or v == "ctrl:mean_of_rules"]
            return g.loc[f"fv:{r}", "acc"], max(g.loc[v, "acc"] for v in others)
        def old_mean(pairs):
            sub_ = [c[(c.vector == v) & (c.target == t)].iloc[0] for v, t in pairs]
            return sum(x.acc * x.n for x in sub_) / sum(x.n for x in sub_)
        v1, v2 = F[name]["v1"], F[name]["v2"]
        arrow = lambda a, b: f"{100 * a:.0f}% → {100 * b:.0f}%"
        d3o, d3b = old_best("distribute_three")
        co, cb = old_best("constant")
        po, _ = old_best("progression")
        md.append(f"| {name} | {arrow(d3o, v1['distribute_three']['own'][0])} | {arrow(d3b, v1['distribute_three']['best'][0])} | "
                  f"{arrow(co, v1['constant']['own'][0])} | {arrow(cb, v1['constant']['best'][0])} | {arrow(po, v1['progression']['own'][0])} | "
                  f"{arrow(old_mean([(f'prog:{d}', f'prog:{d}') for d in DS_]), v2['own'])} | {arrow(old_mean([('prog:pooled', f'prog:{d}') for d in DS_]), v2['pooled'])} | "
                  f"{arrow(old_mean([(f'prog:{d}', f'plus:{d}') for d in DS_]), v2['same'])} | "
                  f"{arrow(old_mean([(f'prog:{d}', f'plus:{e}') for d in DS_ for e in DS_ if d != e]), v2['diff'])} |")
    md.append("\nprogression 的“原”是 4 个 d 各约 120 题的合并，“留”几乎只有 d=±1（见 F2），两者的题目构成不同。\n")

    # F4 (11/09). The v1 mixed-d progression vector is specific on held-out items (F1) but was not on the original
    # test split (D1). Held-out items are ~87% |d| = 1, the original split about half: split F1's paired comparison by
    # |d|, reweight it to the original |d| mix (stratified bootstrap), and give the unpaired Newcombe interval that
    # D1's method yields on the same held-out numbers. Runs after F1-F3, so their bootstrap draws are unchanged.
    import random as _random
    import rpm_gen as G

    def orig_test_absd(cfg, rule="progression"):
        """|d| of every item in rule_fv.py's original test split of `rule`, rebuilt without a model (same draws)."""
        rg = _random.Random(cfg["seed"])
        ALL = G.RULES + ["copy"]
        new_item = lambda r: G.gen_copy_item(rg) if r == "copy" else G.gen_item(r, rg)
        shot = lambda r: G.gen_copy_item(rg)["matrix"] if r == "copy" else G.gen_matrix(r, rg)
        pool = {r: [shot(r) for _ in range(300)] for r in ALL}
        out_, first, used = [], None, set()
        for r in ALL:
            for split in ("train", "valid", "test"):
                for _ in range(cfg[f"n_{split}"]):
                    it = new_item(r)
                    G.build_prompt(it, rg.sample(pool[r], cfg["K"]), "corrupted", rg)   # the only variant that draws
                    if r == rule and split == "test":
                        first = first or it["matrix"]
                        out_.append(abs(it["matrix"][0][1] - it["matrix"][0][0]))
                    elif r == rule:
                        used.add(tuple(map(tuple, it["matrix"])))
            if r == rule:
                return np.array(out_), first, used

    def prog_space():
        """Every progression query matrix gen_item can produce (enumerated with gen_matrix's and make_item's filters)."""
        from itertools import permutations
        sp = set()
        for d in (-2, -1, 1, 2):
            for ss in permutations([s for s in range(G.LO, G.HI + 1) if G.ok(s + 2 * d)], 3):
                m = [[s, s + d, s + 2 * d] for s in ss]
                if G.matrix_rules(m) == ["progression"] and G.matrix_rules(m[:2]) == ["progression"] \
                        and len({tuple(r) for r in m}) == 3 and G.make_item("progression", m) is not None:
                    sp.add(tuple(map(tuple, m)))
        return sp

    cfg0 = json.load(open(os.path.join(root, "v1_K2", "config.json")))
    absd0, first0, used0 = orig_test_absd(cfg0["args"])
    space0 = prog_space()
    n2_all, n2_used = sum(abs(m[0][1] - m[0][0]) == 2 for m in space0), sum(abs(m[0][1] - m[0][0]) == 2 for m in used0)
    assert first0 == cfg0["example"]["progression"]["matrix"], "rebuilt original test split differs from config.json"
    w1 = float((absd0 == 1).mean())
    rng4 = np.random.default_rng(4)

    def strat(x1, x2):
        bs = w1 * x1[rng4.integers(0, len(x1), (B, len(x1)))].mean(1) + (1 - w1) * x2[rng4.integers(0, len(x2), (B, len(x2)))].mean(1)
        return w1 * x1.mean() + (1 - w1) * x2.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    md.append("### F4. v1 混合 d 的 progression 向量：按 d=±1 / ±2 拆开，按原测试集的构成重新加权\n")
    md.append(f"F1 里 progression 的“自己 − 其他最高”在四个规模上都显著，D1（原测试集）里 3B、14B、32B 的区间都含 0。"
              f"留出题里 d=±1 占 87–88%，原测试集（按种子重建，不需要模型）{len(absd0)} 题里 d=±1 占 {100 * w1:.1f}%。"
              f"d=±2 的查询矩阵一共只有 {n2_all} 个（枚举，d=±1 有 {len(space0) - n2_all} 个），原 train / valid 用掉了 {n2_used} 个，所以留出题里的 d=±2 已经接近穷尽。"
              f"下表把 F1 的逐题配对比较按 d=±1 / ±2 拆开（“其他最高”沿用 F1 选的那个向量），再按原测试集的构成加权（分层 bootstrap）。"
              f"最后一列是 D1 那种不配对的 Newcombe 区间，算在同一批留出题上。p 都未校正，只作探索。\n")
    md.append("| 规模 | d=±1：n | 自己 / 其他最高 | 准确率差 | p | logit 差 | p | d=±2：n | 自己 / 其他最高 | 准确率差 | p | logit 差 | p | 加权：准确率差 | 加权：logit 差 | 全部留出题，不配对 Newcombe |")
    md.append("|---|" + "---|" * 15)
    F4 = {}
    for name in iter_models(have):
        df = load_items(name)
        C, M, _ = item_table(df, "v1", "progression", 1.0)
        best = F[name]["v1"]["progression"]["best_other"]
        mat = df[(df.task == "v1") & (df.target == "progression") & (df.cond == "none")].set_index("item").matrix.reindex(C.index)
        a1 = (mat.map(lambda m: abs(int(m[1]) - int(m[0]))) == 1).to_numpy()
        da, dm = (C["fv:progression"] - C[best]).to_numpy(), (M["fv:progression"] - M[best]).to_numpy()
        e = {"w1_orig": w1, "best_other": best}
        cells = [name]
        for lab, msk in (("d1", a1), ("d2", ~a1)):
            pa = pair_acc(C["fv:progression"][msk], C[best][msk])
            pm = pair_margin(M["fv:progression"][msk], M[best][msk])
            e[lab] = {"n": int(msk.sum()), "own": float(C["fv:progression"][msk].mean()), "best": float(C[best][msk].mean()), "acc": pa, "lgt": pm}
            cells += [str(int(msk.sum())), f"{100 * e[lab]['own']:.0f}% / {100 * e[lab]['best']:.0f}%", fmt_d(pa), fmt_p(pa[3]), fmt_d(pm, False), fmt_p(pm[3])]
        e["reweighted_acc"], e["reweighted_lgt"] = strat(da[a1], da[~a1]), strat(dm[a1], dm[~a1])
        n_ = len(C)
        e["newcombe_all"] = newcombe(int(C["fv:progression"].sum()), n_, int(C[best].sum()), n_)
        cells += [fmt_d(e["reweighted_acc"]), fmt_d(e["reweighted_lgt"], False), fmt_d(e["newcombe_all"])]
        md.append("| " + " | ".join(cells) + " |")
        F4[name] = e
    md.append("")
    J["heldout_prog_by_absd"] = F4

    # F5 (11/09). 32B constant: vectors rebuilt from the top-k heads of the AtP map (as extracted) and of the exact CIE
    # map (exact_cie_check.py), k = 10 / 80; injection layer picked on rule_fv.py's constant valid prompts, as in
    # rule_fv.py (stats_eval.py --headsel_state, v1 part only). Same held-out items as F1, re-run in one batch with all
    # F1 conditions; the rebuilt AtP k=10 vector equals the extracted one (self-check in the run's log).
    dfh = load_items("32B", "stats_eval_headsel")
    if dfh is not None:
        meta_h = json.load(open(os.path.join(SRVA, "Qwen2.5-32B", "stats_eval_headsel", "meta.json")))
        lay_h = {m["name"]: m["layer"] for m in meta_h["headsel"]}
        # same items as the original held-out run? same F1 conditions reproduced?
        o = load_items("32B")
        key_ = ["task", "target", "item", "cond"]
        mg = o[o.task == "v1"].merge(dfh[dfh.task == "v1"], on=key_, suffixes=("_o", "_h"))
        same_items = bool((mg.matrix_o == mg.matrix_h).all() and (mg.answer_o == mg.answer_h).all())
        agree = float((mg.correct_o == mg.correct_h).mean())
        dlp = float(np.abs(mg[[f"{c}_o" for c in LPS]].to_numpy() - mg[[f"{c}_h" for c in LPS]].to_numpy()).max())
        C, M, S = item_table(dfh, "v1", "constant", 1.0)
        others = [c for c in C.columns if (c.startswith("fv:") and c not in ("fv:constant", "fv:copy")) or c == "ctrl:mean_of_rules"]
        best = max(others, key=lambda c: C[c].mean())
        vs = [f"fvk:constant:{s_}{k}" for s_ in ("atp", "exact") for k in (10, 80)]
        res, ps5 = {}, []
        for v in vs:
            res[v] = {"layer": lay_h[v], "acc": wilson(int(C[v].sum()), len(C)), "vs_best_acc": pair_acc(C[v], C[best]),
                      "vs_best_lgt": pair_margin(M[v], M[best])}
            ps5 += [res[v]["vs_best_acc"][3], res[v]["vs_best_lgt"][3]]
        ex = {}
        for k in (10, 80):
            a, b = f"fvk:constant:exact{k}", f"fvk:constant:atp{k}"
            ex[k] = {"acc": pair_acc(C[a], C[b]), "lgt": pair_margin(M[a], M[b])}
            ps5 += [ex[k]["acc"][3], ex[k]["lgt"][3]]
        q = iter(holm(ps5))
        for v in vs:
            res[v]["vs_best_acc_holm"], res[v]["vs_best_lgt_holm"] = next(q), next(q)
        for k in (10, 80):
            ex[k]["acc_holm"], ex[k]["lgt_holm"] = next(q), next(q)
        # do the rebuilt constant vectors take over other rules' items? best fvk accuracy vs the rule's own vector
        intr = {}
        for r in ("distribute_three", "progression", "copy"):
            Cr, _, _ = item_table(dfh, "v1", r, 1.0)
            own = f"fv:{r}"
            if own in Cr:
                top = max(vs, key=lambda c: Cr[c].mean())
                intr[r] = {"own": float(Cr[own].mean()), "best_fvk": top, "best_fvk_acc": float(Cr[top].mean()), "n": len(Cr)}
        md.append("### F5. 32B constant：按精确 CIE 选头 vs 按 AtP 选头（留出题，k=10 / 80）\n")
        md.append(f"`stats_eval.py --headsel_state` 用 AtP 头图（原提取用的）和精确 CIE 头图（`exact_cie_check.py`）的前 k 个头重建 constant 向量，"
                  f"注入层照 `rule_fv.py` 在 constant 自己的 valid 打乱题（{meta_h['headsel'][0]['valid_n']} 题）上选。"
                  f"重建的 AtP k=10 向量和原提取的向量、第 {lay_h['fvk:constant:atp10']} 层完全一致（运行日志里的自检）。"
                  f"测试题和 F1 是同一批（{len(C)} 题，矩阵和答案逐题核对{'一致' if same_items else '不一致'}）；F1 的其他条件在这次运行里重算，"
                  f"和 F1 的逐题对错一致率 {100 * agree:.1f}%（log 概率最大差 {dlp:.3f}，批次组成不同带来的数值差）。"
                  f"“其他最高”是 {best.replace('fv:', '').replace('ctrl:', '')}，和 F1 的定义相同。本节 12 个检验一起做 Holm 校正。\n")
        md.append("| 向量 | 注入层 | 准确率 | 比其他最高：准确率差（百分点） | p | logit 差 | p |")
        md.append("|---|---|---|---|---|---|---|")
        for v in vs:
            e = res[v]
            md.append(f"| {v.replace('fvk:constant:', '').replace('atp', 'AtP k=').replace('exact', '精确 CIE k=')} | {e['layer']} | {fmt_ci(*e['acc'])} | "
                      f"{fmt_d(e['vs_best_acc'])} | {fmt_p(e['vs_best_acc_holm'])} | {fmt_d(e['vs_best_lgt'], False)} | {fmt_p(e['vs_best_lgt_holm'])} |")
        md.append("")
        md.append("| k | 精确 − AtP：准确率差（百分点） | p | logit 差 | p |")
        md.append("|---|---|---|---|---|")
        for k in (10, 80):
            md.append(f"| {k} | {fmt_d(ex[k]['acc'])} | {fmt_p(ex[k]['acc_holm'])} | {fmt_d(ex[k]['lgt'], False)} | {fmt_p(ex[k]['lgt_holm'])} |")
        md.append("")
        md.append("这四个 constant 向量注入别的规则的留出题时，最高的准确率和那条规则自己的向量对比："
                  + "；".join(f"{r} 自己 {100 * e['own']:.0f}%，constant 向量最高 {100 * e['best_fvk_acc']:.0f}%（{e['best_fvk'].replace('fvk:constant:', '')}）" for r, e in intr.items())
                  + "。\n")
        J["heldout_32b_headsel"] = {"same_items": same_items, "agree_with_F1": agree, "max_abs_dlp": dlp, "best_other": best,
                                    "vectors": res, "exact_minus_atp": ex, "intrusion": intr}
    J["heldout"] = F

open(os.path.join(out, "stats_tables.md"), "w").write("\n".join(md) + "\n")
json.dump(J, open(os.path.join(out, "stats.json"), "w"), indent=1, default=float)

# ---------- figure: crossing curves with bootstrap bands ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
RAMP = {"3B": "#86b6ef", "7B": "#3987e5", "14B": "#1c5cab", "32B": "#0d366b"}
fig, axs = plt.subplots(1, 4, figsize=(12, 3.0), sharey=True)
for ax, r in zip(axs, ("constant", "progression", "distribute_three", "copy")):
    for name, _ in iter_sizes():
        f, lo, hi, _l = curves[(name, r)]
        x = np.arange(len(f)) / len(f)
        col = RAMP.get(name, "#d9730d")                    # other families: orange, dashed
        ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(x, f, color=col, lw=2, ls="-" if name in RAMP else "--", label=name)
    ax.axhline(0.5, color="#c3c2b7", lw=0.8, ls="--")
    ax.set_title({"constant": "const", "progression": "prog", "distribute_three": "dist3", "copy": "copy"}[r], loc="left", fontsize=9)
    ax.set_xlabel("relative depth of the patched layer")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel("recovery from patching\nthe final token only")
axs[-1].legend(fontsize=7, frameon=False, title="model", title_fontsize=7)
fig.suptitle("Where the rule reaches the final token, with 95% bootstrap bands over items", x=0.01, ha="left", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(out, "crossing_bands.png"), dpi=170)
print(open(os.path.join(out, "stats_tables.md")).read())
