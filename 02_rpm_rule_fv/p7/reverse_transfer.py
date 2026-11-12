"""P7 reverse_transfer (11/09): the +k task vectors plus:k injected into held-out progression items, i.e. the reverse
of F2's cross-injection (prog:d -> +k task), with the forward direction computed the same way next to it.

usage (in 02_rpm_rule_fv):  python -I p7/reverse_transfer.py [results dir] [out dir]
                            defaults: results/ and stats/p7/ of the folder that holds p7/
Reads stored files only (no model, no GPU), writes <out>/reverse_transfer.md and <out>/reverse_transfer.json:
  results/srvA_1108/Qwen2.5-<size>/stats_eval/items.csv.gz  held-out items of stats_eval.py, task v2. Every v2 vector
      (prog:d, plus:k, pooled, @pooledheads, random) was added, times alpha (1 or 3), to the residual stream at the
      last token after its own injection layer, in the corrupted prompt of every v2 target (prog:d and plus:k items).
  results/srvA_1108/Qwen2.5-<size>/v2_prog_succ/heads.json   injection layers and norms of those vectors
  results/<size>/v2_prog_succ/cross.csv                     original test split (srv0 run), summary only (D2's source)
  results/srvA_1108/Qwen2.5-<size>/prog_resplit/items.csv.gz  only to count its held-out d = +-2 items and to confirm
                                                            that no plus:k vector was injected there
  stats/stats.json                                          F2 as published, for a reproduction check

Definitions as in stats_analysis.py section F: only items the model solves in full context; correct = the top-1 token
is the answer digit; margin = log P(answer) - max log P(other digit) (nats). A progression item's query row is
(q0, q1) with answer q1 + d; a +k item's query is q with answer q + k. Per item and target step t:
  own      the target task's own vector       (reverse: prog:d, forward: plus:k)
  matched  the other task's vector, same step  (reverse: plus:k=d, forward: prog:d=k)
  other    the other task's three remaining vectors, correct and margin averaged per item (as F2 does)
Paired tests (stats_analysis.py's functions, copied below): accuracy difference, exact sign test (= exact McNemar for
0/1 pairs); margin difference, Wilcoxon signed-rank; 95% CIs by bootstrap over items (2000 resamples).
Holm family, per model: the 24 tests of tables 1-2 = {reverse |d|=1, forward |k|=1, forward |k|=2}
x {matched - other, matched - own} x {accuracy, margin} x {alpha 3, alpha 1}. F2's own row is quoted from stats.json
with section F's Holm p. Every other comparison in the output is an interval only (no p).
Neither vector family ever saw the other task: plus:k vectors are built from +k prompts only (means, CIE, layer),
prog:d vectors from progression prompts only.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
root = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(BASE, "results")
out = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(BASE, "stats", "p7")
os.makedirs(out, exist_ok=True)
SRVA = os.path.join(root, "srvA_1108")
PUB = os.path.join(os.path.dirname(root), "stats", "stats.json")
SIZES = [("3B", "."), ("7B", "Qwen2.5-7B"), ("14B", "Qwen2.5-14B"), ("32B", "Qwen2.5-32B")]
DS_ = ["-2", "-1", "+1", "+2"]
GROUPS = {1: ["-1", "+1"], 2: ["-2", "+2"]}
ALPHAS = [3.0, 1.0]
LPS = [f"lp{d}" for d in range(10)]
Z = 1.959963984540054
rng = np.random.default_rng(0)
B = 2000


# ---------- copied from stats_analysis.py ----------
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


def boot_mean(x):
    x = np.asarray(x, float)
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def pair_acc(a, b):
    dlt = np.asarray(a, float) - np.asarray(b, float)
    m, lo, hi = boot_mean(dlt)
    pos, neg = int((dlt > 0).sum()), int((dlt < 0).sum())
    p = stats.binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0
    return m, lo, hi, p


def pair_margin(a, b):
    dlt = np.asarray(a, float) - np.asarray(b, float)
    m, lo, hi = boot_mean(dlt)
    p = stats.wilcoxon(dlt).pvalue if np.any(dlt != 0) else 1.0
    return m, lo, hi, p


def fmt_d(t, pct=True):
    f = (lambda x: f"{100 * x:+.0f}") if pct else (lambda x: f"{x:+.2f}")
    return f"{f(t[0])} [{f(t[1])}, {f(t[2])}]"


# ---------- held-out items ----------
def load_items(name):
    df = pd.read_csv(os.path.join(SRVA, f"Qwen2.5-{name}", "stats_eval", "items.csv.gz"), dtype={"matrix": str})
    df = df[df.task == "v2"].reset_index(drop=True)
    lp, ans = df[LPS].to_numpy(), df.answer.to_numpy().astype(int)
    i = np.arange(len(df))
    oth = lp.copy()
    oth[i, ans] = -np.inf
    df["margin"] = lp[i, ans] - oth.max(1)
    df["correct"] = df.top_is_digit.astype(bool) & (lp.argmax(1) == ans)
    # the number the step acts on: q1 of a progression query row ("ab c|...|q0 q1 ans"), q of a +k row ("q q+k")
    base = np.array([int(m.split("|")[2][1]) if t.startswith("prog:") else int(m[0]) for t, m in zip(df.target, df.matrix)])
    step = np.array([int(t.split(":")[1]) for t in df.target])
    assert (df.answer.to_numpy() == base + step).all(), "answer is not q1 + d (progression) / q + k (+k task)"
    return df


def item_table(df, target, alpha):
    d = df[(df.target == target) & (df.alpha == alpha) & df.full_correct.astype(bool)]
    C = d.pivot(index="item", columns="cond", values="correct").astype(float)
    M = d.pivot(index="item", columns="cond", values="margin")
    S = d.groupby("item").seen_as_shot.first().astype(bool)
    return C, M, S


def arms(df, direction, t, alpha):
    """Per item of target step t: correct (c_) and margin (m_) under none / own / matched / other."""
    tgt, src = (f"prog:{t}", "plus:") if direction == "rev" else (f"plus:{t}", "prog:")
    oth = [src + j for j in DS_ if j != t]
    C, M, S = item_table(df, tgt, alpha)
    f = pd.DataFrame({"t": t, "seen": S.reindex(C.index).to_numpy()}, index=C.index)
    for k, c in (("none", "none"), ("own", tgt), ("matched", src + t)):
        f["c_" + k], f["m_" + k] = C[c], M[c]
    f["c_other"], f["m_other"] = C[oth].mean(axis=1), M[oth].mean(axis=1)
    return f


def group(df, direction, ts, alpha):
    return pd.concat([arms(df, direction, t, alpha) for t in ts])


def describe(f):
    n = len(f)
    e = {"n": n, "n_by_step": {t: int((f.t == t).sum()) for t in DS_ if (f.t == t).any()}}
    for k in ("none", "own", "matched"):
        e[k] = wilson(int(f["c_" + k].sum()), n)
    e["other"] = boot_mean(f.c_other)                     # mean of three 0/1 outcomes per item: bootstrap CI
    e["margin_mean"] = {k: float(f["m_" + k].mean()) for k in ("none", "own", "matched", "other")}
    return e


TESTS = [("acc_matched_vs_other", "c_matched", "c_other", pair_acc), ("lgt_matched_vs_other", "m_matched", "m_other", pair_margin),
         ("acc_matched_vs_own", "c_matched", "c_own", pair_acc), ("lgt_matched_vs_own", "m_matched", "m_own", pair_margin)]


def tested(f):
    e = describe(f)
    for nm, a, b, fn in TESTS:
        e[nm] = fn(f[a], f[b])
    return e


def ci_only(f):
    """Exploratory rows: paired differences with bootstrap CIs, no p (outside the Holm family)."""
    e = describe(f)
    for nm, a, b, _ in TESTS:
        e[nm] = boot_mean(f[a].to_numpy() - f[b].to_numpy())
    return e


def two_sample(x, y):
    """mean(x) - mean(y) on two independent item sets; bootstrap 95% CI resampling each set separately."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1) - y[rng.integers(0, len(y), (B, len(y)))].mean(1)
    return x.mean() - y.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def counts(f):
    return {"n": len(f), "none": int(f.c_none.sum()), "own": int(f.c_own.sum()), "matched": int(f.c_matched.sum()),
            "other_of_3n": int(round(3 * f.c_other.sum()))}


# ---------- original test split (srv0), summary only, D2's counting ----------
def orig_split(sub):
    c = pd.read_csv(os.path.join(root, sub, "v2_prog_succ", "cross.csv"))
    O = {}
    for a in ALPHAS:
        ca = c[c.alpha == a]

        def cnt(pairs):
            rows = [ca[(ca.vector == v) & (ca.target == t)].iloc[0] for v, t in pairs]
            return int(sum(round(r.acc * r.n) for r in rows)), int(sum(r.n for r in rows))
        for direction in ("rev", "fwd"):
            tg, src = ((lambda t: f"prog:{t}"), "plus:") if direction == "rev" else ((lambda t: f"plus:{t}"), "prog:")
            for g, ts in GROUPS.items():
                kn = {"none": cnt([("none", tg(t)) for t in ts]), "own": cnt([(tg(t), tg(t)) for t in ts]),
                      "matched": cnt([(src + t, tg(t)) for t in ts]),
                      "other": cnt([(src + j, tg(t)) for t in ts for j in DS_ if j != t])}
                e = {k: {"k": kk, "n": nn, "acc": wilson(kk, nn)} for k, (kk, nn) in kn.items()}
                e["n_items"] = kn["none"][1]
                e["n_by_step"] = {t: int(ca[(ca.vector == "none") & (ca.target == tg(t))].n.iloc[0]) for t in ts}
                e["matched_vs_other"] = newcombe(*kn["matched"], *kn["other"])
                e["matched_vs_own"] = newcombe(*kn["matched"], *kn["own"])
                O[f"alpha={a:g}|{direction}|{g}"] = e
    return O


pub = json.load(open(PUB))["heldout"]
J = {"definitions": __doc__, "holm_family": "per model: {reverse |d|=1, forward |k|=1, forward |k|=2} x {matched-other, matched-own} "
     "x {accuracy (exact sign test), margin (Wilcoxon)} x {alpha 3, alpha 1} = 24 tests",
     "formats": {"none/own/matched": "Wilson [acc, lo, hi]", "other": "[mean of the three, bootstrap lo, hi]",
                 "acc_*/lgt_* in rev_d1, fwd_k1, fwd_k2": "[mean paired difference, bootstrap lo, hi, unadjusted p]; *_holm = Holm-adjusted p",
                 "acc_*/lgt_* in rev_by_d, rev_d1_strict": "[mean paired difference, bootstrap lo, hi] (no test)",
                 "asym_d1": "forward minus reverse of the per-item difference, |d|=1: [diff, lo, hi], two-sample bootstrap",
                 "orig_split": "key alpha|direction|abs step; arms {k, n, acc: Wilson}; other pools the three vectors (n = 3 x items); "
                               "matched_vs_* = Newcombe [diff, lo, hi]",
                 "accuracy units": "proportions (0-1); margins in nats"},
     "models": {}}
for name, sub in SIZES:
    df = load_items(name)
    # injection layers and norms; the layer column of items.csv.gz must agree with heads.json
    h = json.load(open(os.path.join(SRVA, f"Qwen2.5-{name}", "v2_prog_succ", "heads.json")))
    vecs = [f"{p}:{t}" for p in ("prog", "plus") for t in DS_]
    nl = {v: {"layer": int(h["best_layer"][v]), "norm": float(h["norm"][v])} for v in vecs}
    lay = df[df.cond.isin(vecs)].groupby("cond").layer.agg(lambda s: set(s.astype(int)))
    assert all(lay[v] == {nl[v]["layer"]} for v in vecs), f"{name}: injection layers differ from heads.json"
    R = {"vectors": nl, "checks": {"layers_match_heads_json": True, "answers_are_base_plus_step": True}}
    for a in ALPHAS:
        A = {}
        rev1, fwd1, fwd2 = group(df, "rev", GROUPS[1], a), group(df, "fwd", GROUPS[1], a), group(df, "fwd", GROUPS[2], a)
        A["rev_d1"], A["fwd_k1"], A["fwd_k2"] = tested(rev1), tested(fwd1), tested(fwd2)
        # asymmetry at |d| = 1 (descriptive): forward minus reverse of the per-item effects, independent item sets
        A["asym_d1"] = {"acc_matched_vs_own": two_sample(fwd1.c_matched - fwd1.c_own, rev1.c_matched - rev1.c_own),
                        "acc_matched_vs_other": two_sample(fwd1.c_matched - fwd1.c_other, rev1.c_matched - rev1.c_other),
                        "lgt_matched_vs_own": two_sample(fwd1.m_matched - fwd1.m_own, rev1.m_matched - rev1.m_own)}
        # exploratory (intervals only): each d, the stricter subset, and the d = +-2 held-out items (counts)
        A["rev_by_d"] = {t: ci_only(arms(df, "rev", t, a)) for t in GROUPS[1]}
        A["rev_d1_strict"] = ci_only(rev1[~rev1.seen.astype(bool)])
        A["rev_d1_strict"]["note"] = "items whose matrix never appeared as a shot in the prog:d extraction prompts"
        A["rev_d2_counts"] = {t: counts(arms(df, "rev", t, a)) for t in GROUPS[2]}
        A["fwd_by_k"] = {t: describe(arms(df, "fwd", t, a)) for t in DS_}
        R[f"alpha={a:g}"] = A
    keys = [(f"alpha={a:g}", g, t) for a in ALPHAS for g in ("rev_d1", "fwd_k1", "fwd_k2") for t, *_ in TESTS]
    for (a, g, t), q in zip(keys, holm([R[a][g][t][3] for a, g, t in keys])):
        R[a][g][t + "_holm"] = float(q)
    R["orig_split"] = orig_split(sub)
    srvA_cross = os.path.join(SRVA, f"Qwen2.5-{name}", "v2_prog_succ", "cross.csv")
    R["checks"]["cross_csv_srv0_equals_srvA"] = open(srvA_cross, "rb").read() == open(os.path.join(root, sub, "v2_prog_succ", "cross.csv"), "rb").read()
    # prog_resplit: balanced held-out d = +-2 items exist there, but were plus:k vectors injected?
    pr = pd.read_csv(os.path.join(SRVA, f"Qwen2.5-{name}", "prog_resplit", "items.csv.gz"), usecols=["task", "cond", "alpha", "d", "full_correct"])
    v2d2 = pr[(pr.task == "v2") & (pr.cond == "none") & (pr.alpha == 3.0) & (pr.d.abs() == 2)]
    R["prog_resplit"] = {"plus_injected": bool(pr.cond.str.startswith("plus:").any()),
                         "n_d2_items_v2_solved_full": int(v2d2.full_correct.astype(bool).sum()), "n_d2_items_v2": len(v2d2)}
    # F2 reproduction (alpha 3, forward, all four k): point estimates and unadjusted p must equal stats.json
    f2 = pub[name]["v2"]
    fall = group(df, "fwd", DS_, 3.0)
    dlt = (fall.c_matched - fall.c_other).to_numpy()
    pos, neg = int((dlt > 0).sum()), int((dlt < 0).sum())
    mine = {"same": fall.c_matched.mean(), "diff": fall.c_other.mean(), "acc": dlt.mean(),
            "p_acc": stats.binomtest(pos, pos + neg, 0.5).pvalue,
            "lgt": (fall.m_matched - fall.m_other).mean(), "p_lgt": stats.wilcoxon(fall.m_matched - fall.m_other).pvalue}
    theirs = {"same": f2["same"], "diff": f2["diff"], "acc": f2["acc_same_vs_diff"][0], "p_acc": f2["acc_same_vs_diff"][3],
              "lgt": f2["lgt_same_vs_diff"][0], "p_lgt": f2["lgt_same_vs_diff"][3]}
    ok = all(np.isclose(mine[k], theirs[k], rtol=1e-6, atol=0) for k in mine)
    n_ok = {t: int((fall.t == t).sum()) for t in DS_} == {t: int(f2["n_plus_by_k"][t]) for t in DS_}
    n_ok &= {t: R["alpha=3"]["rev_by_d"][t]["n"] if t in GROUPS[1] else R["alpha=3"]["rev_d2_counts"][t]["n"] for t in DS_} == \
        {t: int(f2["n_prog_by_d"][t]) for t in DS_}
    assert ok and n_ok, f"{name}: F2 not reproduced: {mine} vs {theirs}"
    R["checks"]["F2_reproduced"] = True
    R["F2_published"] = {k: f2[k] for k in ("n_plus_by_k", "same", "diff", "acc_same_vs_diff", "acc_same_vs_diff_holm",
                                            "lgt_same_vs_diff", "lgt_same_vs_diff_holm")}
    J["models"][name] = R

# ---------- markdown ----------
M_ = J["models"]
N = list(M_)
big = ["7B", "14B", "32B"]
pc = lambda x: f"{100 * x:.0f}%"
pp = lambda x: f"{100 * x:+.0f}"
span = lambda xs, f=pp: f"{f(min(xs))} 到 {f(max(xs))}"
nby = lambda e: f"{e['n']}（{' / '.join(str(e['n_by_step'][t]) for t in e['n_by_step'])}）"
r3, r1 = ({n: M_[n][f"alpha={a:g}"] for n in N} for a in ALPHAS)
O = {n: M_[n]["orig_split"] for n in N}
norm_ratio = {n: float(np.mean([M_[n]["vectors"][f"plus:{t}"]["norm"] / M_[n]["vectors"][f"prog:{t}"]["norm"] for t in DS_])) for n in N}
max_dlayer = max(abs(M_[n]["vectors"][f"plus:{t}"]["layer"] - M_[n]["vectors"][f"prog:{t}"]["layer"]) for n in N for t in DS_)
prs = [M_[n]["prog_resplit"] for n in N]
n_d2 = {n: {t: r3[n]["rev_d2_counts"][t]["n"] for t in GROUPS[2]} for n in N}
# every qualitative claim of the summary is checked here: a rerun on changed data fails instead of printing it
assert all(r[n]["rev_d1"][t + "_holm"] < 1e-3 for r in (r3, r1) for n in N for t in ("acc_matched_vs_other", "lgt_matched_vs_other"))
own3 = {n: r3[n]["rev_d1"]["acc_matched_vs_own"] for n in N}
assert all(r3[n]["rev_d1"]["acc_matched_vs_own_holm"] >= 0.05 and abs(own3[n][0]) <= 0.05 for n in ("3B", "14B"))
assert all(r3[n]["rev_d1"]["acc_matched_vs_own_holm"] < 1e-3 and own3[n][0] <= -0.10 for n in ("7B", "32B"))
assert all(r3[n]["fwd_k1"]["acc_matched_vs_own_holm"] >= 0.05 for n in N)
as3 = {n: r3[n]["asym_d1"]["acc_matched_vs_own"] for n in N}
as1 = {n: r1[n]["asym_d1"]["acc_matched_vs_own"] for n in N}
assert [n for n in N if as3[n][1] > 0] == ["3B", "7B", "32B"] and as1["14B"][2] < 0
assert all(r[n]["asym_d1"]["lgt_matched_vs_own"][2] < 0 for r in (r3, r1) for n in ["14B"])
assert all(not p["plus_injected"] for p in prs) and all(n_d2[n] == {"-2": 1, "+2": 3} for n in N)
assert all(O[n]["alpha=3|rev|2"]["matched_vs_own"][2] < 0 for n in big) and O["3B"]["alpha=3|rev|2"]["matched_vs_own"][1] > 0
assert all(norm_ratio[n] > 1 for n in N)

md = ["# P7 反向迁移：+k 向量注入 progression 留出题，和 F2 的正向并排\n"]
md.append(
    f"1. **反向迁移按步长特异。**留出的 progression 题（d=±1，每个规模 {min(r3[n]['rev_d1']['n'] for n in N)}–{max(r3[n]['rev_d1']['n'] for n in N)} 题）注入 +k 任务的向量，"
    f"α=3 时步长对上的 plus:k=d 答对 {span([r3[n]['rev_d1']['matched'][0] for n in N], pc)}，另外三个 plus:k 平均 {span([r3[n]['rev_d1']['other'][0] for n in N], pc)}，"
    f"差 {span([r3[n]['rev_d1']['acc_matched_vs_other'][0] for n in N])} 个百分点；α=1 时差 {span([r1[n]['rev_d1']['acc_matched_vs_other'][0] for n in N])}。"
    "四个规模、两个 α，准确率差和 logit 差 Holm 校正后都是 p < 0.001。")
small = sorted(round(-100 * own3[n][0]) for n in ("3B", "14B"))
assert small[0] >= 0
md.append(
    f"2. **和 progression 自己的 prog:d 比**，α=3 时 plus:k=d 在 3B、14B 上只低 {small[0]}–{small[1]} 个百分点（"
    + "、".join(f"{fmt_d(own3[n])}" for n in ("3B", "14B")) + f"，Holm p = {fmt_p(r3['3B']['rev_d1']['acc_matched_vs_own_holm'])} / {fmt_p(r3['14B']['rev_d1']['acc_matched_vs_own_holm'])}），"
    "在 7B、32B 上低十几个百分点（" + "、".join(f"{fmt_d(own3[n])}" for n in ("7B", "32B")) + "，p < 0.001）；α=1 时是 "
    + "、".join(f"{n} {pp(r1[n]['rev_d1']['acc_matched_vs_own'][0])}" for n in N)
    + f"（Holm p = {' / '.join(fmt_p(r1[n]['rev_d1']['acc_matched_vs_own_holm']) for n in N)}）。")
md.append(
    "3. **d=±1 上和正向（F2 的方向）比，不对称不大，而且随 α 变。**正向 prog:d=k 比 +k 任务自己的 plus:k 差 "
    f"{span([r3[n]['fwd_k1']['acc_matched_vs_own'][0] for n in N])} 个百分点（k=±1，α=3，Holm 后都不显著）。“对上 − 自己”的正向减反向（表 3）："
    "α=3 时 " + "、".join(f"{n} {pp(as3[n][0])}" for n in N) + "（3B、7B、32B 区间不含 0）；α=1 时 "
    + "、".join(f"{n} {pp(as1[n][0])}" for n in N) + f"（14B 反而是反向更完整，{fmt_d(as1['14B'])}）。按 logit 差，14B 两个 α 都是反向更完整。")
md.append(
    f"4. **明显的不对称在 d=±2，但留出题测不了。**`stats_eval` 的留出题里 d=±2 每个规模只有 d=−2 1 题、d=+2 3 题；"
    f"`prog_resplit` 有 {min(p['n_d2_items_v2_solved_full'] for p in prs)}–{max(p['n_d2_items_v2_solved_full'] for p in prs)} 道 d=±2 留出题（v2 风格提示，完整上下文答对），但那次没有注入 plus 向量。"
    "只看原测试集（汇总数，不配对，见表 4 的说明），α=3 时 7B / 14B / 32B 的 plus:±2 注入 d=±2 题答对 "
    f"{' / '.join(pc(O[n]['alpha=3|rev|2']['matched']['acc'][0]) for n in big)}，比 prog:±2 自己低 "
    f"{' / '.join(f'{-100 * O[n]['alpha=3|rev|2']['matched_vs_own'][0]:.0f}' for n in big)} 个百分点；正向 prog:±2 注入 k=±2 的 +k 留出题答对 "
    f"{' / '.join(pc(r3[n]['fwd_k2']['matched'][0]) for n in big)}，和 plus:±2 自己比 {' / '.join(pp(r3[n]['fwd_k2']['acc_matched_vs_own'][0]) for n in big)}。"
    f"3B 反过来：原测试集上 prog:±2 在自己的题上只有 {pc(O['3B']['alpha=3|rev|2']['own']['acc'][0])}，plus:±2 有 {pc(O['3B']['alpha=3|rev|2']['matched']['acc'][0])}；"
    f"+k 留出题上正向 prog:±2 比 plus:±2 低 {-100 * r3['3B']['fwd_k2']['acc_matched_vs_own'][0]:.0f}。")
step_ratio = {n: [M_[n]["vectors"][f"plus:{t}"]["norm"] / M_[n]["vectors"][f"prog:{t}"]["norm"] for t in DS_] for n in N}
assert min(min(v) for v in step_ratio.values()) >= 0.95
md.append(
    "5. 反向注入的向量并不更小：plus:k 的范数和同一步长的 prog:d 相当或更大（每个步长的比值 ≥ "
    f"{min(min(v) for v in step_ratio.values()):.2f}，四个步长平均 " + "、".join(f"{n} {norm_ratio[n]:.2f}" for n in N) + " 倍），"
    f"注入层相差不超过 {max_dlayer} 层（表 6）。\n")

md.append("## 做法\n")
md.append("- **题**：`stats_eval.py` 的留出题（task v2），只用完整上下文答对的题，判对和 logit 差的定义同 `stats_analysis.py` 的 F 节。"
          "反向 = 目标 `prog:d` 的 progression 题，注入 `plus:k`；主分析是 `prog:+1`、`prog:-1` 合并（d=±1）。"
          "正向 = F2 的方向，目标 `plus:k` 的 +k 题，注入 `prog:d`，这里按 |k| 拆开，k=±1 和反向的 d=±1 用的是同一组“对上”的向量（`prog:±1`、`plus:±1`）。")
md.append("- **每题四个数**：不注入；**自己的向量**（反向 `prog:d`，正向 `plus:k`）；**对上的迁移向量**（反向 `plus:k=d`，正向 `prog:d=k`）；"
          "**其他三个迁移向量**（反向 k≠d 的三个 `plus:k`，正向 d≠k 的三个 `prog:d`），逐题平均对错和 logit 差，和 F2 一样。"
          "`plus:k` 来自“[x] [x+k]”的 +k 任务；progression 题的查询行是 (q0, q1)、答案 q1+d，只有 k=d 时 q1+k 才是答案，所以 k=d 叫“对上”。")
md.append("- **注入**：每个向量乘 α（3 或 1），加在它自己的注入层（在自己任务的 valid 上选的）输出的最后一个 token 上。"
          "`plus:k` 只用 +k 题提取（head means、CIE、选层），`prog:d` 只用 progression 题，两类向量都没见过对方的题。")
md.append("- **检验**：逐题配对；准确率差用精确符号检验（0/1 时就是精确 McNemar），logit 差（nats）用 Wilcoxon 符号秩检验；区间是对题目 bootstrap 2000 次。"
          "**Holm 校正的范围**：每个模型内，表 1、表 2 里的 24 个检验（反向 d=±1、正向 k=±1、正向 k=±2 × “对上 − 其他”“对上 − 自己” × 准确率、logit 差 × α=3、α=1），表里是校正后的 p。"
          "F2 那一行照抄 `stats/stats.json`，p 是 F 节 16 个检验的 Holm。表 3–5 只给区间，没有 p，也没有做多重校正。")
ck = lambda key: all(M_[n]["checks"][key] for n in N)
assert ck("F2_reproduced") and ck("cross_csv_srv0_equals_srvA") and ck("layers_match_heads_json")
md.append("- **自检**：四个规模都按这里的算法复算出了 F2（每个 k 和每个 d 的题数、k 相同 / 不同的准确率、两个差值和未校正的 p，和 `stats.json` 一致；区间是另一串 bootstrap 抽样，所以不比）；"
          "srv0 和 srvA 的 `cross.csv` 逐字节相同；`items.csv.gz` 里每个向量的注入层和 `heads.json` 一致；每道题的答案都等于 q1+d（progression）或 q+k（+k 任务）。\n")

LAB = {"rev_d1": "反向：plus:k → prog 题，d=±1", "fwd_k1": "正向：prog:d → +k 题，k=±1", "fwd_k2": "正向：prog:d → +k 题，k=±2"}


def main_row(name, g, e):
    t = [fmt_d(e["acc_matched_vs_other"]), fmt_p(e["acc_matched_vs_other_holm"]), fmt_d(e["lgt_matched_vs_other"], False),
         fmt_p(e["lgt_matched_vs_other_holm"]), fmt_d(e["acc_matched_vs_own"]), fmt_p(e["acc_matched_vs_own_holm"]),
         fmt_d(e["lgt_matched_vs_own"], False), fmt_p(e["lgt_matched_vs_own_holm"])]
    return f"| {name} | {LAB[g]} | {nby(e)} | {pc(e['none'][0])} | {fmt_ci(*e['own'])} | {fmt_ci(*e['matched'])} | {pc(e['other'][0])} | " + " | ".join(t) + " |"


for a, tab in ((3.0, 1), (1.0, 2)):
    md.append(f"## 表 {tab}：α={a:g}，两个方向并排（留出题，逐题配对）\n")
    if a == 3.0:
        md.append("“自己的向量”“对上的迁移向量”后面是 Wilson 95% 区间。F2 原表那一行是 4 个 k 合并、F 节的数（`stats_tables.md`），这里 k=±1 和 k=±2 两行合起来就是那批题。\n")
    md.append("| 规模 | 方向（题） | n（按 d 或 k） | 不注入 | 自己的向量 | 对上的迁移向量 | 其他三个迁移向量 | 对上 − 其他：准确率（百分点） | p | logit 差 | p | 对上 − 自己：准确率（百分点） | p | logit 差 | p |")
    md.append("|---|" + "---|" * 14)
    for n in N:
        A = M_[n][f"alpha={a:g}"]
        for g in ("rev_d1", "fwd_k1", "fwd_k2"):
            md.append(main_row(n, g, A[g]))
        if a == 3.0:
            f2 = M_[n]["F2_published"]
            md.append(f"| {n} | 正向，F2 原表（4 个 k 合并） | {sum(f2['n_plus_by_k'].values())} | – | – | {pc(f2['same'])} | {pc(f2['diff'])} | "
                      f"{fmt_d(f2['acc_same_vs_diff'])} | {fmt_p(f2['acc_same_vs_diff_holm'])} | {fmt_d(f2['lgt_same_vs_diff'], False)} | "
                      f"{fmt_p(f2['lgt_same_vs_diff_holm'])} | – | – | – | – |")
    md.append("")

md.append("## 表 3：d=±1 上的不对称（正向 k=±1 减反向 d=±1）\n")
md.append("两个方向是两批独立的题，区间是两批各自 bootstrap 2000 次；没有 p，没有做多重校正。“对上 − 自己”越接近 0，迁移过去的向量越接近那个任务自己的向量；"
          "正向 − 反向为正，就是正向迁移得更完整。两个任务的 logit 差不在同一个尺度上（不注入和自己的向量的 logit 差都不一样），logit 那一列只作参考。\n")
md.append("| 规模 | α | 对上 − 自己：正向 | 反向 | 正向 − 反向（百分点） | logit 差：正向 − 反向 | 对上 − 其他：正向 | 反向 | 正向 − 反向（百分点） |")
md.append("|---|---|---|---|---|---|---|---|---|")
for n in N:
    for a in ALPHAS:
        A = M_[n][f"alpha={a:g}"]
        md.append(f"| {n} | {a:g} | {pp(A['fwd_k1']['acc_matched_vs_own'][0])} | {pp(A['rev_d1']['acc_matched_vs_own'][0])} | "
                  f"{fmt_d(A['asym_d1']['acc_matched_vs_own'])} | {fmt_d(A['asym_d1']['lgt_matched_vs_own'], False)} | "
                  f"{pp(A['fwd_k1']['acc_matched_vs_other'][0])} | {pp(A['rev_d1']['acc_matched_vs_other'][0])} | {fmt_d(A['asym_d1']['acc_matched_vs_other'])} |")
md.append("")

md.append("## 表 4：原测试集的汇总数（反向的 d=±2 只能看这里；不配对）\n")
md.append("留出题里 d=±2 的 progression 题每个规模只有 2 个 d 合计 4 题（表 5），`prog_resplit` 的 d=±2 留出题没有注入 plus 向量，所以 d=±2 的反向迁移只能用 srv0 上原测试集的 `cross.csv`"
          "（D2 用的那份，和 srvA 重跑的逐字节相同）：每个 d 约 120 题，按 |d| 合并。差值是 Newcombe 区间，按 D2 的近似：配对的两组按独立样本算，“其他三个”把三个向量的结果当成 3n 次。"
          "原测试集的 d=±2 progression 矩阵几乎都在提取 `prog:d` 的 train / valid 里当过题目（每个 d 只有 60 个矩阵，train / valid 用掉 57–59 个，见 F2 的说明），"
          "所以反向的“自己”（`prog:±2`）在这里可能偏高；`plus:k` 只用 +k 题提取，“对上”“其他三个”两列不受影响。正向的 +k 题和 `prog:d` 的提取无关。"
          "|d|=1 那一列可以和表 1 的留出题对照。格式：对上 / 其他三个 / 自己 / 不注入（%）。\n")
md.append("| 规模 | α | n：反向 \\|d\\|=1 / 2，正向 \\|k\\|=2 | 反向 \\|d\\|=1 | 反向 \\|d\\|=2 | 反向 \\|d\\|=2：对上 − 其他 | 对上 − 自己 | 正向 \\|k\\|=2 | 正向 \\|k\\|=2：对上 − 自己 |")
md.append("|---|---|---|---|---|---|---|---|---|")
four = lambda e: " / ".join(f"{100 * e[k]['acc'][0]:.0f}" for k in ("matched", "other", "own", "none"))
for n in N:
    for a in ALPHAS:
        o = lambda d_, g: O[n][f"alpha={a:g}|{d_}|{g}"]
        md.append(f"| {n} | {a:g} | {o('rev', 1)['n_items']} / {o('rev', 2)['n_items']}，{o('fwd', 2)['n_items']} | {four(o('rev', 1))} | {four(o('rev', 2))} | "
                  f"{fmt_d(o('rev', 2)['matched_vs_other'])} | {fmt_d(o('rev', 2)['matched_vs_own'])} | {four(o('fwd', 2))} | {fmt_d(o('fwd', 2)['matched_vs_own'])} |")
md.append("")

md.append("## 表 5：反向按 d 拆开、更严的子集、d=±2 的留出题（探索，只有区间）\n")
st = {(n, a): M_[n][f"alpha={a:g}"]["rev_d1_strict"]["acc_matched_vs_own"] for n in N for a in ALPHAS}
assert all(st[(n, 3.0)][2] < 0 for n in ("7B", "32B"))
n_seen = {n: r3[n]["rev_d1"]["n"] - r3[n]["rev_d1_strict"]["n"] for n in N}
md.append("区间是对题目 bootstrap 2000 次，未做多重校正。更严的子集去掉了在 `prog:d` 提取提示里当过示例矩阵的题"
          f"（d=±1 的留出题里有 {min(n_seen.values())}–{max(n_seen.values())} 题当过，剩 {r3['3B']['rev_d1_strict']['n']} 题），这只关系到“自己”那一列（`plus:k` 没见过 progression 题）。"
          f"子集上 7B、32B 的“对上 − 自己”仍是负的（α=3：{fmt_d(st[('7B', 3.0)])}、{fmt_d(st[('32B', 3.0)])}），"
          f"3B、14B 在子集上是 α=3 {pp(st[('3B', 3.0)][0])} / {pp(st[('14B', 3.0)][0])}、α=1 {pp(st[('3B', 1.0)][0])} / {pp(st[('14B', 1.0)][0])}，n 太小，区间很宽。\n")
md.append("| 规模 | α | 题 | n | 不注入 | 自己 prog:d | 对上 plus:k=d | 其他三个 | 对上 − 其他（百分点） | 对上 − 自己（百分点） | logit 差：对上 − 自己 |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|")
for n in N:
    for a in ALPHAS:
        A = M_[n][f"alpha={a:g}"]
        for lab, e in [(f"d={t}", A["rev_by_d"][t]) for t in GROUPS[1]] + [("d=±1，更严子集", A["rev_d1_strict"])]:
            md.append(f"| {n} | {a:g} | {lab} | {e['n']} | {pc(e['none'][0])} | {pc(e['own'][0])} | {pc(e['matched'][0])} | {pc(e['other'][0])} | "
                      f"{fmt_d(e['acc_matched_vs_other'])} | {fmt_d(e['acc_matched_vs_own'])} | {fmt_d(e['lgt_matched_vs_own'], False)} |")
md.append("")
md.append("d=±2 的留出题（n 太小，不做检验，只列答对题数；“其他三个”是三个向量合计，分母 3n）：\n")
md.append("| 规模 | α | d | n | 不注入 | 自己 prog:d | 对上 plus:k=d | 其他三个 |")
md.append("|---|---|---|---|---|---|---|---|")
for n in N:
    for a in ALPHAS:
        for t, c in M_[n][f"alpha={a:g}"]["rev_d2_counts"].items():
            md.append(f"| {n} | {a:g} | {t} | {c['n']} | {c['none']}/{c['n']} | {c['own']}/{c['n']} | {c['matched']}/{c['n']} | {c['other_of_3n']}/{3 * c['n']} |")
md.append("")

md.append("## 表 6：注入层和向量范数（`heads.json`，srvA 重跑，和 srv0 逐位相同）\n")
md.append("α 乘在这个范数上。“范数比”是同一步长的 plus:k 除以 prog:d，四个步长的平均。\n")
md.append("| 规模 | prog:d 注入层（d=−2 / −1 / +1 / +2） | plus:k 注入层 | prog:d 范数 | plus:k 范数 | 范数比 plus / prog |")
md.append("|---|---|---|---|---|---|")
for n in N:
    v = M_[n]["vectors"]
    cell = lambda fam, key, f: " / ".join(f(v[fam + ":" + t][key]) for t in DS_)
    md.append(f"| {n} | {cell('prog', 'layer', str)} | {cell('plus', 'layer', str)} | {cell('prog', 'norm', lambda x: f'{x:.0f}')} | "
              f"{cell('plus', 'norm', lambda x: f'{x:.0f}')} | {norm_ratio[n]:.2f} |")
md.append("")

open(os.path.join(out, "reverse_transfer.md"), "w").write("\n".join(md) + "\n")
J["norm_ratio_plus_over_prog"] = norm_ratio
J["summary_claims_checked"] = True
json.dump(J, open(os.path.join(out, "reverse_transfer.json"), "w"), indent=1, ensure_ascii=False, default=float)
print("\n".join(md))
