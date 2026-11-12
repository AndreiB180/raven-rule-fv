"""Phase-2 statistics and figures: python stats_attr.py <results root> <out dir> [run name, default main]

<results root>/<model>/<run>/ holds attr_fv.py's outputs (items.csv.gz, behavior.csv, layer_sweep.csv, summary.json,
geometry_*.csv) and attr_transplant.py's (transplant_items.csv.gz).
Per item and condition (corrupted held-out test prompts, items the model solves in full context only, as in phase 1):
  acc      top-1 token over the whole vocabulary is the answer token
  dom_acc  the answer has the highest log P among the candidates of the target attribute's value domain (10 digits for
           size / color, 7 shape words for shape), i.e. margin > 0; needed for cross-domain cells, where a vector from a
           digit attribute could push the top-1 token out of the shape words without changing their order
  margin   log P(answer) - max log P(other candidate of the same domain), nats (= logit difference)
Source vector s injected into target task t:
  diag                    s = t
  SR-OA same domain       same rule (progression: same d), other attribute, both digit attributes (size <-> color)
  SR-OA cross domain      same rule, digit attribute <-> shape (constant and distribute_three only)
  OR-SA / OR-OA           other rule (progression with another d counts as another rule), same / other attribute
Gate (11/09 review): a task whose own vector raises layer-choice accuracy on its valid prompts by less than 20 points is
left out as a target and as a source in the "gated" summaries ("all" keeps every task); such rows are flagged (floor).
Tests: paired accuracy differences, exact sign test (= exact McNemar for 0/1 pairs); paired margin differences,
Wilcoxon; 95% bootstrap intervals over items (2000 resamples); Holm over each model's family of per-target tests.
Main comparison: same-rule-other-attribute vector vs the best other-rule vector of the target's own attribute, picked on
the same items (conservative), in three groups: same domain, cross domain, swapped attribute order (E3b).
Pooled summaries average sources within a target, then targets with equal weight; bootstrap stratified by target.
"""
import json
import os
import sys
import zlib

import numpy as np
import pandas as pd
from scipy import stats

root, out = sys.argv[1], sys.argv[2]
RUN = sys.argv[3] if len(sys.argv) > 3 else "main"
os.makedirs(out, exist_ok=True)
MODELS = ["Qwen2.5-3B", "Qwen2.5-7B", "Qwen2.5-14B", "Qwen2.5-32B", "Meta-Llama-3.1-8B"]
SHORT = {"Qwen2.5-3B": "Qwen 3B", "Qwen2.5-7B": "Qwen 7B", "Qwen2.5-14B": "Qwen 14B", "Qwen2.5-32B": "Qwen 32B",
         "Meta-Llama-3.1-8B": "Llama 8B"}
ORDER = ["const@size", "const@color", "const@shape", "dist3@size", "dist3@color", "dist3@shape",
         "prog+1@size", "prog+1@color", "prog-1@size", "prog-1@color", "prog+2@size", "prog+2@color", "prog-2@size", "prog-2@color"]
NUMERIC = ("size", "color")
GATE = 0.20
B = 2000
rng = np.random.default_rng(0)
LP = [f"lp{j}" for j in range(17)]
METRICS = {"acc": "全词表 top-1", "dom_acc": "值域内准确率"}


def rule_of(t):
    return t.split("@")[0]


def attr_of(t):
    return t.split("@")[1]


def category(t, s):
    if s == t:
        return "diag"
    if rule_of(s) == rule_of(t):
        return "SR-OA same domain" if attr_of(s) in NUMERIC and attr_of(t) in NUMERIC else "SR-OA cross domain"
    return "OR-SA" if attr_of(s) == attr_of(t) else "OR-OA"


CATS = ["none", "diag", "SR-OA same domain", "SR-OA cross domain", "loo", "OR-SA", "OR-OA", "random", "randdir", "mean_all"]
CAT_ZH = {"diag": "对角线（同规则同属性）", "SR-OA same domain": "同规则、异属性、同值域（size↔color）",
          "SR-OA cross domain": "同规则、跨值域（数字↔形状）", "OR-SA": "异规则、同属性", "OR-OA": "异规则、异属性",
          "none": "不注入", "random": "随机头", "randdir": "同范数随机方向", "loo": "同规则其他属性的均值向量",
          "mean_all": "全体任务均值"}
RULE_ZH = {"const": "constant", "dist3": "dist3", "prog+1": "progression +1", "prog-1": "progression −1"}


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj


def boot_mean(x):
    x = np.asarray(x, float)
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def strat_boot(groups):
    """Equal-weight mean over groups (list of arrays), bootstrap within each group."""
    groups = [np.asarray(g, float) for g in groups if len(g)]
    if not groups:
        return (np.nan, np.nan, np.nan)
    m = np.mean([g.mean() for g in groups])
    bs = np.zeros(B)
    for g in groups:
        bs += g[rng.integers(0, len(g), (B, len(g)))].mean(1)
    bs /= len(groups)
    return m, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def sign_p(d):
    d = np.asarray(d, float)
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    return stats.binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0


def pair_test(a, b):
    """Paired difference a - b over items: mean, bootstrap CI, exact sign test p (0/1 data) or Wilcoxon p."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    m, lo, hi = boot_mean(d)
    if set(np.unique(np.r_[a, b])) <= {0.0, 1.0}:
        p = sign_p(d)
    else:
        p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return m, lo, hi, p


def fmt_d(t, pct=True):
    f = (lambda x: f"{100 * x:+.0f}") if pct else (lambda x: f"{x:+.2f}")
    return f"{f(t[0])} [{f(t[1])}, {f(t[2])}]"


def fmt_ci(t):
    return "–" if t is None or np.isnan(t[0]) else f"{100 * t[0]:.0f}% [{100 * t[1]:.0f}, {100 * t[2]:.0f}]"


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def load(model):
    d = os.path.join(root, model, RUN)
    f = os.path.join(d, "items.csv.gz")
    if not os.path.exists(f):
        return None
    df = pd.read_csv(f, dtype={"tmat": str})
    lp = df[LP].to_numpy()
    ans = df.ans_col.to_numpy().astype(int)
    shape_t = ans >= 10
    dom = np.zeros_like(lp, dtype=bool)
    dom[shape_t, 10:] = True
    dom[~shape_t, :10] = True
    i = np.arange(len(df))
    oth = np.where(dom, lp, -np.inf)
    oth[i, ans] = -np.inf
    df["margin"] = lp[i, ans] - oth.max(1)
    df["acc"] = df.correct.astype(bool).astype(float)
    df["dom_acc"] = (df.margin > 0).astype(float)
    df = df[df.full_correct.astype(bool)]
    ls = pd.read_csv(os.path.join(d, "layer_sweep.csv"))
    gain = {t: float(g.acc.max() - g.base.iloc[0]) for t, g in ls.groupby("task")}
    return {"df": df, "beh": pd.read_csv(os.path.join(d, "behavior.csv")), "gain": gain, "dir": d}


def tables(d, split, alpha, tasks, metric):
    """{target: (C, M)}: items x conditions of `metric` and margin, items complete across conditions."""
    out_ = {}
    ds = d[(d.split == split) & ((d.alpha == alpha) | (d.cond == "none"))]
    for t in tasks:
        x = ds[ds.target == t]
        if x.empty:
            continue
        C = x.pivot_table(index="item", columns="cond", values=metric, aggfunc="first").dropna()
        M = x.pivot_table(index="item", columns="cond", values="margin", aggfunc="first").loc[C.index]
        out_[t] = (C, M)
    return out_


def fv_cols(C, keep):
    return [c for c in C.columns if c.startswith("fv:") and c[3:] in keep]


def pooled(acc, keep):
    """Category means (sources averaged within target, targets equal weight) + paired differences."""
    cats = {c: [] for c in CATS}
    diffs = {"SR-OA same domain - OR-SA mean": [], "SR-OA cross domain - OR-SA mean": [], "loo - OR-SA mean": [],
             "diag - SR-OA same domain": [], "diag - SR-OA cross domain": []}
    for t, (C, M) in acc.items():
        if t not in keep:
            continue
        fvs = fv_cols(C, keep)
        by = {}
        for c in fvs:
            by.setdefault(category(t, c[3:]), []).append(c)
        for k, cs in by.items():
            cats[k].append(C[cs].mean(axis=1).values)
        cats["none"].append(C["none"].values)
        rnd = [c for c in C.columns if c.startswith("random")]
        if rnd:
            cats["random"].append(C[rnd].mean(axis=1).values)
        for c, k in (("randdir", "randdir"), ("mean_all", "mean_all"), (f"loo:{t}", "loo")):
            if c in C:
                cats[k].append(C[c].values)
        if "OR-SA" in by:
            base = C[by["OR-SA"]].mean(axis=1).values
            for k in ("SR-OA same domain", "SR-OA cross domain"):
                if k in by:
                    diffs[f"{k} - OR-SA mean"].append(C[by[k]].mean(axis=1).values - base)
            if f"loo:{t}" in C:
                diffs["loo - OR-SA mean"].append(C[f"loo:{t}"].values - base)
        if "diag" in by:
            for k in ("SR-OA same domain", "SR-OA cross domain"):
                if k in by:
                    diffs[f"diag - {k}"].append(C[by["diag"]].mean(axis=1).values - C[by[k]].mean(axis=1).values)
    res = {k: (strat_boot(v), len(v), int(sum(len(x) for x in v))) for k, v in cats.items() if v}
    dres = {k: (strat_boot(v), len(v), int(sum(len(x) for x in v)), sign_p(np.concatenate(v))) for k, v in diffs.items() if v}
    return res, dres


def best_orsa(C, t, keep):
    orsa = [c for c in fv_cols(C, keep) if category(t, c[3:]) == "OR-SA"]
    return max(orsa, key=lambda c: C[c].mean()) if orsa else None


md = ["# 第二阶段（跨属性）统计表", "",
      "由 `stats_attr.py` 生成。测试题都是留出的目标属性矩阵（没在本任务的提取和选层里出现过），只用模型在完整上下文里答对的题。"
      "“全词表 top-1”= 全词表第一名是答案；“值域内准确率”= 答案在目标属性的候选值（数字属性 10 个数字，形状 7 个词）里 log 概率最高，"
      "跨值域的格子以它为准。差值是百分点，[ ] 是 95% bootstrap 区间。“筛后”去掉了自己的向量在 valid 选层时提升不到 20 个百分点的任务"
      "（既不当目标也不当来源）。", ""]
R = {m: load(m) for m in MODELS}
have = [m for m in MODELS if R[m] is not None]
J, pooled_rows, rule_rows, group_rows, slot_rows, swap_rows, e4 = {}, [], [], [], [], [], []

# ---------------- gate table ----------------
md.append("## 0. 门槛：每个任务自己的向量在 valid 选层时的提升\n")
md.append("提升 = 最佳注入层的准确率 − 不注入（都在用来选层的 valid 打乱题上）。低于 20 个百分点的标“底部”，筛后的汇总不含它们。\n")
md.append("| 模型 | " + " | ".join(t for t in ORDER[:10]) + " |")
md.append("|---|" + "---|" * 10)
gated = {}
for m in have:
    g = R[m]["gain"]
    gated[m] = {t for t, v in g.items() if v >= GATE}
    md.append(f"| {SHORT[m]} | " + " | ".join((f"{100 * g[t]:+.0f}" + ("（底部）" if g[t] < GATE else "")) if t in g else "–"
                                             for t in ORDER[:10]) + " |")
md.append("")

for m in have:
    d = R[m]["df"]
    tasks = [t for t in ORDER if t in set(d.target)]
    J[m] = {"tasks": tasks, "gated": sorted(gated[m]), "tests": []}
    alphas = sorted(a for a in d.alpha.unique() if a > 0)
    for split in ("test", "test_multi"):
        for alpha in alphas:
            for metric in METRICS:
                acc = tables(d, split, alpha, tasks, metric)
                if not acc:
                    continue
                J[m][f"{split}_a{alpha:g}_{metric}"] = {t: {c: float(C[c].mean()) for c in C.columns} | {"n": int(len(C))}
                                                        for t, (C, M) in acc.items()}
                for gate_name, keep in (("all", set(tasks)), ("gated", gated[m] & set(tasks))):
                    res, dres = pooled(acc, keep)
                    for k, (ci, nt, ni) in res.items():
                        pooled_rows.append({"model": m, "split": split, "alpha": alpha, "metric": metric, "gate": gate_name,
                                            "category": k, "acc": ci[0], "lo": ci[1], "hi": ci[2], "n_targets": nt, "n_items": ni})
                    for k, (ci, nt, ni, p) in dres.items():
                        pooled_rows.append({"model": m, "split": split, "alpha": alpha, "metric": metric, "gate": gate_name,
                                            "category": "diff: " + k, "acc": ci[0], "lo": ci[1], "hi": ci[2], "n_targets": nt,
                                            "n_items": ni, "p_sign_unadj": p})
                    if split != "test":
                        continue
                    # ---- by rule ----
                    for rk in ("const", "dist3", "prog+1", "prog-1"):
                        sub = {t: v for t, v in acc.items() if rule_of(t) == rk}
                        res_r, dres_r = pooled(sub, keep)
                        row = {"model": m, "alpha": alpha, "metric": metric, "gate": gate_name, "rule": rk}
                        for k in ("none", "diag", "SR-OA same domain", "SR-OA cross domain", "OR-SA"):
                            row[k] = res_r[k][0][0] if k in res_r else None
                        for k in ("SR-OA same domain - OR-SA mean", "SR-OA cross domain - OR-SA mean"):
                            row[k] = dres_r[k][0][0] if k in dres_r else None
                        rule_rows.append(row)
                    # ---- grouped: same-rule other attribute vs best other-rule same attribute (per target) ----
                    for grp in ("SR-OA same domain", "SR-OA cross domain"):
                        dl = []
                        for t, (C, M) in acc.items():
                            if t not in keep:
                                continue
                            b = best_orsa(C, t, keep)
                            srcs = [c for c in fv_cols(C, keep) if category(t, c[3:]) == grp]
                            if b is None or not srcs:
                                continue
                            dl.append((C[srcs].mean(axis=1) - C[b]).values)
                        if dl:
                            ci = strat_boot(dl)
                            group_rows.append({"model": m, "alpha": alpha, "metric": metric, "gate": gate_name, "group": grp,
                                               "diff": ci[0], "lo": ci[1], "hi": ci[2], "n_targets": len(dl),
                                               "p_sign_unadj": sign_p(np.concatenate(dl))})
    # ---- per-target tests (simple test split; full-vocab metric for digit targets, in-domain for shape targets) ----
    for alpha in alphas:
        accA = tables(d, "test", alpha, tasks, "acc")
        accD = tables(d, "test", alpha, tasks, "dom_acc")
        for t in tasks:
            C, M = (accD if attr_of(t) == "shape" else accA)[t]
            own = f"fv:{t}"
            rnd = [c for c in C.columns if c.startswith("random")]
            b = best_orsa(C, t, set(tasks))
            if own in C and rnd:
                J[m]["tests"].append({"alpha": alpha, "target": t, "test": "own vs random heads",
                                      "acc": pair_test(C[own], C[rnd].mean(axis=1)), "lgt": pair_test(M[own], M[rnd].mean(axis=1))})
            srcs = [c for c in fv_cols(C, set(tasks)) if category(t, c[3:]).startswith("SR-OA")] + ([f"loo:{t}"] if f"loo:{t}" in C else [])
            for c in srcs:
                if b is not None:
                    J[m]["tests"].append({"alpha": alpha, "target": t, "test": f"{c} vs best other rule same attribute ({b})",
                                          "acc": pair_test(C[c], C[b]), "lgt": pair_test(M[c], M[b])})
    # ---- E3b swapped order: same-name / same-slot vs best other-rule same attribute ----
    dsw = d[d.split == "test_swap"]
    for alpha in sorted(a for a in dsw.alpha.unique() if a > 0):
        for metric in METRICS:
            acc = tables(d, "test_swap", alpha, [t for t in tasks if attr_of(t) in NUMERIC], metric)
            dl_name, dl_slot = [], []
            for t, (C, M) in acc.items():
                o = f"{rule_of(t)}@{'color' if attr_of(t) == 'size' else 'size'}"
                b = best_orsa(C, t, set(tasks))
                if f"fv:{t}" not in C or f"fv:{o}" not in C or b is None:
                    continue
                swap_rows.append({"model": m, "alpha": alpha, "metric": metric, "target": t, "n": len(C), "none": float(C["none"].mean()),
                                  "same_name": float(C[f"fv:{t}"].mean()), "same_slot": float(C[f"fv:{o}"].mean()),
                                  "best_orsa": float(C[b].mean()), "randdir": float(C["randdir"].mean()) if "randdir" in C else np.nan,
                                  "name_vs_slot": pair_test(C[f"fv:{t}"], C[f"fv:{o}"]), "slot_vs_orsa": pair_test(C[f"fv:{o}"], C[b])})
                dl_name.append((C[f"fv:{t}"] - C[b]).values)
                dl_slot.append((C[f"fv:{o}"] - C[b]).values)
            for grp, dl in (("swapped: same-name - best OR-SA", dl_name), ("swapped: same-slot - best OR-SA", dl_slot)):
                if dl:
                    ci = strat_boot(dl)
                    group_rows.append({"model": m, "alpha": alpha, "metric": metric, "gate": "all", "group": grp, "diff": ci[0],
                                       "lo": ci[1], "hi": ci[2], "n_targets": len(dl), "p_sign_unadj": sign_p(np.concatenate(dl))})
    # Holm over the model's per-target family
    ps = [x[k][3] for x in J[m]["tests"] for k in ("acc", "lgt")]
    adj = holm(ps) if ps else []
    for i, x in enumerate(J[m]["tests"]):
        x["acc_holm"], x["lgt_holm"] = float(adj[2 * i]), float(adj[2 * i + 1])
    # ---- slot leak ----
    dd = d[d.split == "test"].copy()
    dd["cat"] = [("none" if c == "none" else category(t, c[3:]) if c.startswith("fv:") else "loo" if c.startswith("loo") else "control")
                 for t, c in zip(dd.target, dd.cond)]
    dd = dd[dd.cat != "control"]
    attr = dd.target.str.split("@").str[1].to_numpy()
    tc = dd.top_col.to_numpy().astype(int)
    left_same = np.select([attr == "size", attr == "color", attr == "shape"],
                          [dd.left_size.to_numpy(), dd.left_color.to_numpy(), dd.left_shape.to_numpy()])
    oth = np.zeros(len(dd), bool)
    for a in ("size", "color", "shape"):
        oth |= (attr != a) & ((tc == dd[f"ans_{a}"].to_numpy()) | (tc == dd[f"left_{a}"].to_numpy()))
    cls = np.where(dd.acc.to_numpy() > 0, "answer", np.where(tc < 0, "non-candidate", np.where(tc == left_same, "left cell, same attribute",
                   np.where(oth, "other slot", np.where((tc >= 10) != (attr == "shape"), "other domain", "other value, same domain")))))
    dd["out"] = cls
    for (a, c), g in dd.groupby(["alpha", "cat"]):
        vc = g.out.value_counts(normalize=True)
        slot_rows.append({"model": m, "alpha": a, "category": c, "n": len(g), **{k: float(v) for k, v in vc.items()}})
    # ---- E4 ----
    f = os.path.join(R[m]["dir"], "transplant_items.csv.gz")
    if os.path.exists(f):
        ti = pd.read_csv(f)
        ti["prog"] = (ti.pick == "prog").astype(float)
        for at in NUMERIC:
            da = ti[ti.attr == at]
            none = da[da.cond == "none"].set_index("item").prog
            for a in sorted(x for x in da.alpha.unique() if x > 0):
                P = da[da.alpha == a].pivot_table(index="item", columns="cond", values="prog", aggfunc="first")
                P["none"] = none
                P = P.dropna()
                row = {"model": m, "attr": at, "alpha": a, "n": len(P), **{c: float(P[c].mean()) for c in P.columns}}
                if "prog other attr" in P and "random direction" in P:
                    row["other_vs_rand"] = pair_test(P["prog other attr"], P["random direction"])
                if "prog other attr" in P and "prog same attr" in P:
                    row["same_vs_other"] = pair_test(P["prog same attr"], P["prog other attr"])
                e4.append(row)

pooled_df = pd.DataFrame(pooled_rows)
pooled_df.to_csv(os.path.join(out, "pooled.csv"), index=False)
pd.DataFrame(rule_rows).to_csv(os.path.join(out, "by_rule.csv"), index=False)
pd.DataFrame(group_rows).to_csv(os.path.join(out, "groups.csv"), index=False)
slots = pd.DataFrame(slot_rows).fillna(0)
slots.to_csv(os.path.join(out, "slot_leak.csv"), index=False)
pd.DataFrame([{k: (v[0] if isinstance(v, tuple) else v) for k, v in r.items()} for r in swap_rows]).to_csv(os.path.join(out, "swap.csv"), index=False)

# ---------------- tables ----------------
md.append("## 1. 行为（完整上下文 / 打乱 / 零样本，留出测试题）\n")
md.append("| 模型 | 任务 | n | 完整上下文 | 打乱 | 零样本 | 多规则题：完整 | 多规则题：打乱 |")
md.append("|---|---|---|---|---|---|---|---|")
for m in have:
    b = R[m]["beh"]
    for t in [x for x in ORDER if x in set(b.task)]:
        s = b[(b.task == t) & (b.split == "test")].iloc[0]
        mm = b[(b.task == t) & (b.split == "test_multi")]
        mt = f"{100 * mm.iloc[0].full:.0f}% | {100 * mm.iloc[0].corrupted:.0f}%" if len(mm) else "– | –"
        md.append(f"| {SHORT[m]} | {t} | {int(s.n)} | {100 * s.full:.0f}% | {100 * s.corrupted:.0f}% | {100 * s.zero:.0f}% | {mt} |")
md.append("")

md.append("## 2. 按类别汇总的恢复率（打乱测试题，目标任务等权，区间按目标分层 bootstrap）\n")
LAB = {"diff: SR-OA same domain - OR-SA mean": "同规则同值域 − 异规则同属性", "diff: SR-OA cross domain - OR-SA mean": "同规则跨值域 − 异规则同属性",
       "diff: loo - OR-SA mean": "同规则均值向量 − 异规则同属性", "diff: diag - SR-OA same domain": "对角线 − 同规则同值域",
       "diff: diag - SR-OA cross domain": "对角线 − 同规则跨值域"}
for split in ("test", "test_multi"):
    for gate_name in ("all", "gated"):
        for metric in METRICS:
            sub = pooled_df[(pooled_df.split == split) & (pooled_df.gate == gate_name) & (pooled_df.metric == metric)]
            if sub.empty:
                continue
            md.append(f"### {'简单题' if split == 'test' else '多规则题'} · {'筛前（全部任务）' if gate_name == 'all' else '筛后'} · {METRICS[metric]}\n")
            cols = ["none", "diag", "SR-OA same domain", "SR-OA cross domain", "loo", "OR-SA", "OR-OA", "random", "randdir"]
            md.append("| 模型 | α | " + " | ".join(CAT_ZH.get(c, c) for c in cols) + " |")
            md.append("|---|---|" + "---|" * len(cols))
            for m in have:
                for a in sorted(sub[sub.model == m].alpha.unique()):
                    r = sub[(sub.model == m) & (sub.alpha == a)].set_index("category")
                    md.append(f"| {SHORT[m]} | {a:g} | " + " | ".join(fmt_ci((r.loc[c, 'acc'], r.loc[c, 'lo'], r.loc[c, 'hi'])) if c in r.index else "–"
                                                                 for c in cols) + " |")
            md.append("")
            ds = sub[sub.category.str.startswith("diff")]
            if not ds.empty:
                md.append("配对差（逐题；“异规则同属性”取这些向量的平均；p 未校正，精确符号检验）：\n")
                md.append("| 模型 | α | 比较 | 差（百分点）[95% 区间] | 目标数 | 题数 | p |")
                md.append("|---|---|---|---|---|---|---|")
                for r in ds.itertuples():
                    md.append(f"| {SHORT[r.model]} | {r.alpha:g} | {LAB[r.category]} | {100 * r.acc:+.0f} [{100 * r.lo:+.0f}, {100 * r.hi:+.0f}] | "
                              f"{r.n_targets} | {r.n_items} | {fmt_p(r.p_sign_unadj)} |")
                md.append("")

md.append("## 3. 按规则分开（简单题）\n")
md.append("每条规则自己的目标任务：constant、dist3 有 size、color、shape 三个目标，progression ±1 只有 size、color。同值域 = size↔color；跨值域 = 数字属性↔shape（只有 constant、dist3）。\n")
rr = pd.DataFrame(rule_rows)
for gate_name in ("all", "gated"):
    for metric in METRICS:
        sub = rr[(rr.gate == gate_name) & (rr.metric == metric)] if len(rr) else rr
        if sub.empty:
            continue
        md.append(f"### {'筛前' if gate_name == 'all' else '筛后'} · {METRICS[metric]}\n")
        md.append("| 模型 | α | 规则 | 不注入 | 对角线 | 同规则同值域 | 同规则跨值域 | 异规则同属性 | 同值域 − 异规则同属性 | 跨值域 − 异规则同属性 |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in sub.to_dict("records"):
            def f_(k, sign=False):
                v = r.get(k)
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    return "–"
                return f"{100 * v:+.0f}" if sign else f"{100 * v:.0f}%"
            md.append(f"| {SHORT[r['model']]} | {r['alpha']:g} | {RULE_ZH[r['rule']]} | {f_('none')} | {f_('diag')} | {f_('SR-OA same domain')} | "
                      f"{f_('SR-OA cross domain')} | {f_('OR-SA')} | {f_('SR-OA same domain - OR-SA mean', True)} | {f_('SR-OA cross domain - OR-SA mean', True)} |")
        md.append("")

md.append("## 4. 主比较：同规则、异属性 vs 最好的异规则、同属性（逐目标配对，三组）\n")
md.append("每个目标任务：同规则异属性向量（同组内多个就取平均）减去在同一批题上最好的异规则同属性向量。组内目标等权，区间按目标分层 bootstrap；p 是精确符号检验，未校正。"
          "换序组用 E3b 的题（格内 size、color 对调），同名 = 同一属性名的向量，同位 = 原顺序里占这个槽位的向量。\n")
md.append("| 模型 | α | 指标 | 筛选 | 组 | 差（百分点）[95% 区间] | 目标数 | p |")
md.append("|---|---|---|---|---|---|---|---|")
GZ = {"SR-OA same domain": "同值域", "SR-OA cross domain": "跨值域", "swapped: same-name - best OR-SA": "换序：同名", "swapped: same-slot - best OR-SA": "换序：同位"}
for r in group_rows:
    md.append(f"| {SHORT[r['model']]} | {r['alpha']:g} | {METRICS[r['metric']]} | {'筛前' if r['gate'] == 'all' else '筛后'} | {GZ[r['group']]} | "
              f"{100 * r['diff']:+.0f} [{100 * r['lo']:+.0f}, {100 * r['hi']:+.0f}] | {r['n_targets']} | {fmt_p(r['p_sign_unadj'])} |")
md.append("")
md.append("### 4b. 逐目标（筛前；数字目标用全词表 top-1，形状目标用值域内准确率；Holm 校正后的 p）\n")
md.append("| 模型 | α | 目标 | 比较 | 准确率差 | p | logit 差 | p |")
md.append("|---|---|---|---|---|---|---|---|")
for m in have:
    for x in J[m]["tests"]:
        md.append(f"| {SHORT[m]} | {x['alpha']:g} | {x['target']} | {x['test']} | {fmt_d(x['acc'])} | {fmt_p(x['acc_holm'])} | "
                  f"{fmt_d(x['lgt'], False)} | {fmt_p(x['lgt_holm'])} |")
md.append("")

md.append("## 5. 槽位泄漏：注入后 top-1 输出了什么（简单题）\n")
md.append("“别的槽位”= 答案格或左边一格里另一个属性的值；“左格同属性”= 左边一格目标属性的值（constant 题的答案本来就等于它，已算进“答对”）。\n")
oc = ["answer", "left cell, same attribute", "other slot", "other domain", "other value, same domain", "non-candidate"]
oc_zh = ["答对", "左格同属性", "别的槽位", "另一值域", "同值域其他值", "非候选 token"]
md.append("| 模型 | α | 注入的向量 | n | " + " | ".join(oc_zh) + " |")
md.append("|---|---|---|---|" + "---|" * len(oc))
for r in slots.to_dict("records"):
    md.append(f"| {SHORT[r['model']]} | {r['alpha']:g} | {CAT_ZH.get(r['category'], r['category'])} | {r['n']} | "
              + " | ".join(f"{100 * r.get(c, 0):.0f}%" for c in oc) + " |")
md.append("")

md.append("## 6. 换序对照（E3b）：格内 size 和 color 对调，`(color 7, size 5, shape circle)`\n")
md.append("向量都是在原顺序上提取的。同名 = 同一属性名的向量（槽位变了），同位 = 原顺序里占这个槽位的另一个数字属性的向量（同规则、同 d）。p 未校正。\n")
md.append("| 模型 | α | 指标 | 目标 | n | 不注入 | 同名 | 同位 | 最好的异规则同属性 | 同名 − 同位 | p | 同位 − 最好异规则 | p |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for x in swap_rows:
    md.append(f"| {SHORT[x['model']]} | {x['alpha']:g} | {METRICS[x['metric']]} | {x['target']} | {x['n']} | {100 * x['none']:.0f}% | {100 * x['same_name']:.0f}% | "
              f"{100 * x['same_slot']:.0f}% | {100 * x['best_orsa']:.0f}% | {fmt_d(x['name_vs_slot'])} | {fmt_p(x['name_vs_slot'][3])} | "
              f"{fmt_d(x['slot_vs_orsa'])} | {fmt_p(x['slot_vs_orsa'][3])} |")
md.append("")

md.append("## 7. E4 歧义移植：完整上下文里注入 progression 向量，答案从 dist3 翻到 progression 的比例\n")
md.append("size / color 上的 dist3 | progression 歧义题（集合 {a, a+d, a+2d}，查询 [a+d, a+2d]，dist3 答 a，progression 答 a+3d），上下文是 dist3。"
          "“同属性 / 另一属性”指 progression 向量是在哪个属性上提取的（d 相同）。p 是精确符号检验，未校正。\n")
cols = ["none", "prog same attr", "prog other attr", "dist3 same attr", "dist3 other attr", "random direction", "random heads"]
md.append("| 模型 | 属性 | α | n | " + " | ".join(cols) + " | 另一属性 − 随机方向 | p | 同属性 − 另一属性 | p |")
md.append("|---|---|---|---|" + "---|" * len(cols) + "---|---|---|---|")
for r in e4:
    x1, x2 = r.get("other_vs_rand"), r.get("same_vs_other")
    md.append(f"| {SHORT[r['model']]} | {r['attr']} | {r['alpha']:g} | {r['n']} | " + " | ".join(f"{100 * r[c]:.0f}%" if c in r else "–" for c in cols)
              + " | " + (f"{fmt_d(x1)} | {fmt_p(x1[3])}" if x1 else "– | –") + " | " + (f"{fmt_d(x2)} | {fmt_p(x2[3])}" if x2 else "– | –") + " |")
md.append("")

md.append("## 8. 向量几何\n")
md.append("加性分解 v = μ + 规则 + 属性 + 残差（最小二乘）：“只用规则 / 只用属性”是单因素模型解释的平方和占比，“独有”是在另一个因素之外多解释的部分。\n")
md.append("| 模型 | 向量 | 只用规则 | 只用属性 | 规则 + 属性 | 残差 | 规则独有 | 属性独有 |")
md.append("|---|---|---|---|---|---|---|---|")
for m in have:
    f = os.path.join(R[m]["dir"], "geometry_decomposition.csv")
    if os.path.exists(f):
        for r in pd.read_csv(f).itertuples():
            md.append(f"| {SHORT[m]} | {'原始' if r.vectors == 'raw' else '单位化'} | {r.share_rule_only:.2f} | {r.share_attr_only:.2f} | "
                      f"{r.share_rule_plus_attr:.2f} | {r.share_residual:.2f} | {r.unique_rule:.2f} | {r.unique_attr:.2f} |")
md.append("")
for m in have:
    f = os.path.join(R[m]["dir"], "geometry_cosine.csv")
    if os.path.exists(f):
        cs = pd.read_csv(f, index_col=0)
        tk = [t for t in ORDER if t in cs.index]
        sr = [cs.loc[a, b] for a in tk for b in tk if a < b and rule_of(a) == rule_of(b)]
        sa = [cs.loc[a, b] for a in tk for b in tk if a < b and attr_of(a) == attr_of(b) and rule_of(a) != rule_of(b)]
        ot = [cs.loc[a, b] for a in tk for b in tk if a < b and attr_of(a) != attr_of(b) and rule_of(a) != rule_of(b)]
        md.append(f"- {SHORT[m]} 余弦相似度均值：同规则异属性 {np.mean(sr):.2f}（{len(sr)} 对），同属性异规则 {np.mean(sa):.2f}（{len(sa)} 对），"
                  f"规则和属性都不同 {np.mean(ot):.2f}（{len(ot)} 对）")
md.append("")
open(os.path.join(out, "stats_attr_tables.md"), "w").write("\n".join(md))
json.dump(J, open(os.path.join(out, "stats_attr.json"), "w"), indent=1, default=float)

# ---------------- figures ----------------
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
        "#184f95", "#104281", "#0d366b"]
THEMES = {"light": {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "grid": "#e4e3df", "ramp": RAMP},
          "dark": {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "grid": "#383835", "ramp": RAMP[::-1]}}
SERIES = {"light": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"], "dark": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181"]}


def heat(m, split, alpha, metric, theme):
    th = THEMES[theme]
    acc = J[m].get(f"{split}_a{alpha:g}_{metric}")
    if not acc:
        return
    tasks = [t for t in ORDER if t in acc]
    srcs = [f"fv:{t}" for t in tasks]
    extra = ["loo", "random", "randdir", "none"]
    Mx = np.full((len(tasks), len(srcs) + len(extra)), np.nan)
    for i, t in enumerate(tasks):
        a = acc[t]
        for j, s in enumerate(srcs):
            Mx[i, j] = a.get(s, np.nan)
        Mx[i, len(srcs)] = a.get(f"loo:{t}", np.nan)
        Mx[i, len(srcs) + 1] = np.nanmean([a.get(f"random{k}", np.nan) for k in range(3)])
        Mx[i, len(srcs) + 2] = a.get("randdir", np.nan)
        Mx[i, len(srcs) + 3] = a.get("none", np.nan)
    cmap = LinearSegmentedColormap.from_list("seq", th["ramp"])
    cmap.set_bad(th["surface"])
    fig, ax = plt.subplots(figsize=(0.62 * Mx.shape[1] + 2.6, 0.5 * Mx.shape[0] + 1.9), facecolor=th["surface"])
    ax.set_facecolor(th["surface"])
    im = ax.imshow(Mx, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(Mx.shape[0]):
        for j in range(Mx.shape[1]):
            v = Mx[i, j]
            if np.isnan(v):
                continue
            rgba = cmap(v)
            lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=7.5, color="#0b0b0b" if lum > 0.5 else "#f0efec")
    labs = tasks + ["loo", "random heads", "random dir", "none"]
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs, rotation=60, ha="right", fontsize=8, color=th["ink2"])
    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels([t + ("  (floor)" if t not in gated[m] else "") for t in tasks], fontsize=8, color=th["ink2"])
    ax.axvline(len(srcs) - 0.5, color=th["surface"], lw=3)
    for e in [i for i in range(1, len(tasks)) if rule_of(tasks[i]) != rule_of(tasks[i - 1])]:
        ax.axhline(e - 0.5, color=th["surface"], lw=2)
        ax.axvline(e - 0.5, color=th["surface"], lw=2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("injected vector (task it was extracted on)", color=th["ink2"], fontsize=9)
    ax.set_ylabel("target task (corrupted held-out prompts)", color=th["ink2"], fontsize=9)
    ax.set_title(f"{SHORT[m]}: {'recovery accuracy' if metric == 'acc' else 'in-domain accuracy'} (%), alpha = {alpha:g}"
                 + ("" if split == "test" else ", multi-rule items"), color=th["ink"], fontsize=10, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=th["ink2"], labelsize=7, length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"transfer_{m}_{split}_a{alpha:g}_{metric}_{theme}.png"), dpi=200, facecolor=th["surface"])
    plt.close(fig)


def summary(split, alpha, metric, gate_name, theme):
    th = THEMES[theme]
    sub = pooled_df[(pooled_df.split == split) & (pooled_df.alpha == alpha) & (pooled_df.metric == metric) & (pooled_df.gate == gate_name)]
    if sub.empty:
        return
    cats = ["none", "random", "OR-OA", "OR-SA", "SR-OA cross domain", "SR-OA same domain", "loo", "diag"]
    lab = ["none", "random heads", "other rule,\nother attr.", "other rule,\nsame attr.", "same rule,\ncross domain",
           "same rule,\nsame domain", "same rule,\nmean of others", "diagonal"]
    ms = [m for m in have if m in set(sub.model)][:5]
    fig, ax = plt.subplots(figsize=(9.5, 3.8), facecolor=th["surface"])
    ax.set_facecolor(th["surface"])
    w = 0.8 / max(len(ms), 1)
    for k, m in enumerate(ms):
        r = sub[sub.model == m].set_index("category")
        cs = [c for c in cats if c in r.index]
        xs = [cats.index(c) + (k - (len(ms) - 1) / 2) * w for c in cs]
        ax.errorbar(xs, [r.loc[c, "acc"] for c in cs],
                    yerr=[[r.loc[c, "acc"] - r.loc[c, "lo"] for c in cs], [r.loc[c, "hi"] - r.loc[c, "acc"] for c in cs]],
                    fmt="o", ms=5, lw=1.4, capsize=0, color=SERIES[theme][k], mec=th["surface"], mew=1.5, label=SHORT[m])
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(lab, fontsize=8, color=th["ink2"])
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("recovery accuracy" if metric == "acc" else "in-domain accuracy", color=th["ink2"], fontsize=9)
    ax.yaxis.grid(True, color=th["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(th["grid"])
    ax.tick_params(colors=th["ink2"], length=0)
    ax.set_title(f"Cross-attribute transfer, alpha = {alpha:g} ({'all tasks' if gate_name == 'all' else 'gated tasks'}, mean over targets, 95% CI)"
                 + ("" if split == "test" else ", multi-rule items"), color=th["ink"], fontsize=10, loc="left")
    leg = ax.legend(frameon=False, fontsize=8, ncol=len(ms), loc="upper left")
    for txt in leg.get_texts():
        txt.set_color(th["ink"])
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"summary_{split}_a{alpha:g}_{metric}_{gate_name}_{theme}.png"), dpi=200, facecolor=th["surface"])
    plt.close(fig)


for f in os.listdir(out):                       # figures are regenerated from scratch
    if f.endswith(".png"):
        os.remove(os.path.join(out, f))
for theme in THEMES:
    for m in have:
        for alpha in sorted(pooled_df[pooled_df.model == m].alpha.unique()):
            for metric in METRICS:
                heat(m, "test", alpha, metric, theme)
            heat(m, "test_multi", alpha, "acc", theme)
    for alpha in sorted(pooled_df.alpha.unique()):
        for metric in METRICS:
            for gate_name in ("all", "gated"):
                summary("test", alpha, metric, gate_name, theme)
print("models:", have, "->", out)


# =====================================================================================================================
# 11/10 review additions (written to review_tables.md): E4 with matrices as the unit; swapped order averaged over the two
# target classes; prog+1 no-injection baseline with / without cue rows; bf16 ties; E5 chance level and permutations;
# lookup (row continuation) vs set completion on progression and constant targets.
# =====================================================================================================================
import itertools  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import attr_stats_common as SC  # noqa: E402

rv = np.random.default_rng(11)
rmd = ["# 11/10 复核补的分析（`stats_attr.py` 末段生成）", ""]


def e4_block(m, ti, label):
    out_rows = []
    for at in NUMERIC:
        da = ti[ti.attr == at]
        if da.empty:
            continue
        n_items, n_mat, n_q = da.item.nunique(), da.tmat.nunique(), da.qset.nunique()
        dpl = da[da.cond == "none"].groupby("d").item.nunique().to_dict()
        for a in sorted(x for x in da.alpha.unique() if x > 0):
            P = da[da.alpha == a].pivot_table(index="item", columns="cond", values="prog", aggfunc="first")
            meta = da[da.cond == "none"].set_index("item")[["tmat", "d"]].reindex(P.index)
            rnd_other = "random direction (other attr)" if "random direction (other attr)" in P else "random direction"
            r = {"model": m, "design": label, "attr": at, "alpha": a, "n_items": n_items, "n_matrices": n_mat, "n_query_rows": n_q,
                 "d+1_items": dpl.get(1, 0), "d-1_items": dpl.get(-1, 0)}
            for c in ("prog same attr", "prog other attr", "random direction", "random direction (other attr)"):
                if c in P:
                    r[c] = float(P[c].mean())
                    for dv in (1, -1):
                        r[f"{c} d{dv:+d}"] = float(P[c][meta.d == dv].mean())
            if "prog other attr" in P and rnd_other in P:
                dd = (P["prog other attr"] - P[rnd_other]).to_numpy()
                r["other_vs_rand"] = SC.cluster_boot(dd, meta.tmat.to_numpy(), rv)
                r["other_vs_rand_p"] = SC.signflip_p(dd, meta.tmat.to_numpy(), rv)
                r["rand_used"] = rnd_other
                r["n_matrices_flipping"] = int((pd.Series(P["prog other attr"].to_numpy()).groupby(meta.tmat.to_numpy()).sum() > 0).sum())
            if "prog other attr" in P and "prog same attr" in P:
                dd = (P["prog same attr"] - P["prog other attr"]).to_numpy()
                r["same_vs_other"] = SC.cluster_boot(dd, meta.tmat.to_numpy(), rv)
                r["same_vs_other_p"] = SC.signflip_p(dd, meta.tmat.to_numpy(), rv)
            out_rows.append(r)
    return out_rows


e4r = []
for m in have:
    ti = SC.e4_table(R[m]["dir"])
    if ti is not None:
        e4r += e4_block(m, ti, "11/09 (legacy)")
    ti2 = SC.e4_table(R[m]["dir"], "e4v2")
    if ti2 is not None:
        e4r += e4_block(m, ti2, "11/10 v2")
if e4r:
    rmd += ["## E4：以矩阵为统计单位", "",
            "区间按目标矩阵做 cluster bootstrap（一个矩阵的题一起抽），p 是矩阵级 sign-flip 检验（各矩阵的平均差随机变号；≤ 16 个非零矩阵时精确枚举）。"
            "11/09 的旧设计：d=±1 的歧义矩阵里跳过了 dist3@attr 的 train / valid，随机方向配的是同属性向量；"
            "11/10 的 v2：每个属性全部 24 个矩阵、每个 4 道题、d 平衡，另一属性的条件单配一个随机方向（那个向量的层和范数）。", "",
            "| 模型 | 设计 | 属性 | α | 题 / 矩阵 / 查询行 | d=+1 / −1 题数 | 同属性 | 另一属性（d=+1 / d=−1） | 对照随机方向 | 另一属性 − 随机方向 | p | 有翻转的矩阵 | 同属性 − 另一属性 | p |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in e4r:
        if r["alpha"] < 2:
            continue
        rd = r.get(r.get("rand_used", "random direction"), np.nan)
        rmd.append(f"| {SHORT[r['model']]} | {r['design']} | {r['attr']} | {r['alpha']:g} | {r['n_items']} / {r['n_matrices']} / {r['n_query_rows']} | "
                   f"{r['d+1_items']} / {r['d-1_items']} | {100 * r.get('prog same attr', np.nan):.0f}% | "
                   f"{100 * r.get('prog other attr', np.nan):.0f}%（{100 * r.get('prog other attr d+1', np.nan):.0f} / {100 * r.get('prog other attr d-1', np.nan):.0f}） | "
                   f"{100 * rd:.0f}% | {SC.fmt_ci(r['other_vs_rand']) if 'other_vs_rand' in r else '–'} | {SC.fmt_p(r['other_vs_rand_p']) if 'other_vs_rand_p' in r else '–'} | "
                   f"{r.get('n_matrices_flipping', '–')} | {SC.fmt_ci(r['same_vs_other']) if 'same_vs_other' in r else '–'} | {SC.fmt_p(r['same_vs_other_p']) if 'same_vs_other_p' in r else '–'} |")
    rmd.append("")
    pd.DataFrame([{k: (v[0] if isinstance(v, tuple) else v) for k, v in r.items()} for r in e4r]).to_csv(os.path.join(out, "e4_by_matrix.csv"), index=False)

# ---- swapped order: average of the two target classes; original-order diag - same rule averaged likewise ----
swr = []
for m in have:
    d = SC.load_items(R[m]["dir"])
    for rule in ("dist3", "prog+1", "prog-1", "const"):
        for a in sorted(x for x in d.alpha.unique() if x > 0):
            res = {"model": m, "rule": rule, "alpha": a, "gated_pair": all(t in gated[m] for t in (f"{rule}@size", f"{rule}@color"))}
            for metric in ("dom_acc", "margin"):
                nm_sl, dg_sr = [], []
                for at in NUMERIC:
                    t, o = f"{rule}@{at}", f"{rule}@{'color' if at == 'size' else 'size'}"
                    x = d[(d.split == "test_swap") & (d.target == t) & ((d.alpha == a) | (d.cond == "none"))]
                    C = x.pivot_table(index="item", columns="cond", values=metric, aggfunc="first").dropna()
                    if f"fv:{t}" in C and f"fv:{o}" in C:
                        nm_sl.append((C[f"fv:{t}"] - C[f"fv:{o}"]).to_numpy())
                    x = d[(d.split == "test") & (d.target == t) & ((d.alpha == a) | (d.cond == "none"))]
                    C = x.pivot_table(index="item", columns="cond", values=metric, aggfunc="first").dropna()
                    if f"fv:{t}" in C and f"fv:{o}" in C:
                        dg_sr.append((C[f"fv:{t}"] - C[f"fv:{o}"]).to_numpy())
                if len(nm_sl) == 2:
                    res[f"name_minus_slot_{metric}"] = SC.strat(nm_sl, rv)
                    res[f"per_target_{metric}"] = [float(np.mean(v)) for v in nm_sl]
                    # half the difference between the two targets = size-source vector minus color-source vector,
                    # averaged over targets (own generator, so the intervals above do not move)
                    res[f"source_size_minus_color_{metric}"] = SC.strat(
                        [nm_sl[0], -nm_sl[1]], np.random.default_rng(zlib.crc32(f"{m}|{rule}|{a}|{metric}|source".encode())))
                if len(dg_sr) == 2:
                    res[f"diag_minus_sr_{metric}"] = SC.strat(dg_sr, rv)
            swr.append(res)
rmd += ["## 换序：两类目标取平均（判读口径 4 的改法）", "",
        "每类目标上“同名 − 同位”= ±（来源向量强弱差）+（属性名绑定 − 槽位绑定）。两类目标平均后强弱差抵消，平均值估计“属性名绑定 − 槽位绑定”；"
        "原顺序里两类目标平均的“对角线 − 同规则”估计两者之和。两类目标相减再除以 2 是来源强弱差（size 上提取的向量 − color 上提取的向量，两类目标平均）。"
        "准确率是值域内准确率（百分点），logit 是 logit 差（nats）。“两个都过门槛”= size、color 两个向量都过了 20 个百分点的门槛。", "",
        "| 模型 | 规则 | α | 两个都过门槛 | 同名 − 同位（size / color 目标） | 平均：准确率 | 平均：logit | 来源强弱差（size 源 − color 源）：准确率 | 原顺序 对角线 − 同规则：准确率 | logit |",
        "|---|---|---|---|---|---|---|---|---|---|"]
for r in swr:
    if "name_minus_slot_dom_acc" not in r:
        continue
    pt = r["per_target_dom_acc"]
    fl = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
    f1 = lambda t: f"{100 * t[0]:+.1f} [{100 * t[1]:+.1f}, {100 * t[2]:+.1f}]"
    rmd.append(f"| {SHORT[r['model']]} | {r['rule']} | {r['alpha']:g} | {'是' if r['gated_pair'] else '否'} | {100 * pt[0]:+.0f} / {100 * pt[1]:+.0f} | "
               f"{f1(r['name_minus_slot_dom_acc'])} | {fl(r['name_minus_slot_margin'])} | {f1(r['source_size_minus_color_dom_acc'])} | "
               f"{f1(r['diag_minus_sr_dom_acc']) if 'diag_minus_sr_dom_acc' in r else '–'} | {fl(r['diag_minus_sr_margin']) if 'diag_minus_sr_margin' in r else '–'} |")
rmd.append("")

# ---- cue rows: prog+1 no-injection baseline with / without cue rows; tie shares ----
rmd += ["## 提示行和平局", "",
        "提示行 = 示例里前两格（目标属性）等于查询行的行（打乱只换第三格，所以这一行的第三格常是错值）。下表是简单题、完整上下文答对的题。", "",
        "| 模型 | 规则 | 有提示行的题占比 | 不注入准确率：有 / 无提示行 | 平局占比（全部行 / 不注入行） |", "|---|---|---|---|---|"]
for m in have:
    d = SC.load_items(R[m]["dir"])
    x = d[d.split == "test"]
    tie_all = float((x.margin == 0).mean())
    tie_none = float((x[x.cond == "none"].margin == 0).mean())
    for rule in ("dist3", "prog+1", "prog-1", "const"):
        nn = x[(x.cond == "none") & x.target.str.startswith(rule + "@")]
        if nn.empty:
            continue
        cue = nn.n_cue > 0
        rmd.append(f"| {SHORT[m]} | {rule} | {100 * cue.mean():.0f}% | {100 * nn[cue].dom_acc.mean():.0f}% / {100 * nn[~cue].dom_acc.mean():.0f}% | "
                   f"{100 * tie_all:.1f}% / {100 * tie_none:.1f}% |")
rmd.append("")

# ---- E5: chance level and permutations ----
def shares(V, rlab, alab):
    def r2(labs):
        X = np.column_stack([np.ones(len(V))] + [np.array([l == u for l in labs], float) for u in sorted(set(labs))[1:]])
        Bh, *_ = np.linalg.lstsq(X, V, rcond=None)
        return ((X @ Bh - V.mean(0)) ** 2).sum() / ((V - V.mean(0)) ** 2).sum()
    Xf = np.column_stack([np.ones(len(V))] + [np.array([l == u for l in rlab], float) for u in sorted(set(rlab))[1:]]
                         + [np.array([l == u for l in alab], float) for u in sorted(set(alab))[1:]])
    Bh, *_ = np.linalg.lstsq(Xf, V, rcond=None)
    full = ((Xf @ Bh - V.mean(0)) ** 2).sum() / ((V - V.mean(0)) ** 2).sum()
    rr, ra = r2(rlab), r2(alab)
    return rr, ra, full, full - ra, full - rr


e5 = []
for m in have:
    f = os.path.join(R[m]["dir"], "vecs.npz")
    if not os.path.exists(f):
        continue
    z = np.load(f)
    names = [str(n) for n in z["names"]]
    V = z["V"].astype(float)
    rlab = [n.split("@")[0] for n in names]
    alab = [n.split("@")[1] for n in names]
    obs = shares(V, rlab, alab)
    perm_r = np.array([shares(V, list(rv.permutation(rlab)), alab)[0] for _ in range(5000)])
    groups = {}
    for i, rl in enumerate(rlab):
        groups.setdefault(rl, []).append(i)
    uniq_a = []
    for combo in itertools.product(*[list(itertools.permutations(ix)) for ix in groups.values()]):
        lab = list(alab)
        for ix, pm in zip(groups.values(), combo):
            for i, j in zip(ix, pm):
                lab[i] = alab[j]
        uniq_a.append(shares(V, rlab, lab)[4])
    uniq_a = np.array(uniq_a)
    cc = {}
    for kind, W in (("raw", V), ("unit", V / np.linalg.norm(V, axis=1, keepdims=True))):
        Wc = W - W.mean(0)
        U = Wc / np.linalg.norm(Wc, axis=1, keepdims=True)
        cs = U @ U.T
        cc[kind] = (float(np.mean([cs[i, j] for i in range(len(names)) for j in range(i) if rlab[i] == rlab[j]])),
                    float(np.mean([cs[i, j] for i in range(len(names)) for j in range(i) if alab[i] == alab[j] and rlab[i] != rlab[j]])))
    e5.append({"model": m, "rule": obs[0], "attr": obs[1], "full": obs[2], "unique_rule": obs[3], "unique_attr": obs[4],
               "p_rule": float((perm_r >= obs[0] - 1e-12).mean()), "p_unique_attr": float((uniq_a >= obs[4] - 1e-12).mean()),
               "n_restricted": len(uniq_a), "cos_c_same_rule": cc["raw"][0], "cos_c_same_attr": cc["raw"][1],
               "cos_cu_same_rule": cc["unit"][0], "cos_cu_same_attr": cc["unit"][1]})
if e5:
    n_t = 10
    rmd += ["## E5：机会水平和置换检验（原始向量）", "",
            f"随机情况下单因素的期望占比 = 自由度 / (任务数 − 1)：规则 3/{n_t - 1} = {3 / (n_t - 1):.2f}，属性 2/{n_t - 1} = {2 / (n_t - 1):.2f}。"
            "规则占比的 p：任务的规则标签随机打乱 5000 次；属性独有占比的 p：在每条规则内部打乱属性标签（全部排列，受限置换）。"
            "“去均值余弦”= 减去 10 个向量的平均以后，同规则向量对、同属性异规则向量对的平均余弦。", "",
            "| 模型 | 规则占比 | p | 属性占比 | 属性独有 | p（受限置换，排列数） | 去均值余弦（原始向量）：同规则 / 同属性 | 去均值余弦（先单位化）：同规则 / 同属性 |",
            "|---|---|---|---|---|---|---|---|"]
    for r in e5:
        rmd.append(f"| {SHORT[r['model']]} | {r['rule']:.2f} | {SC.fmt_p(r['p_rule'])} | {r['attr']:.2f} | {r['unique_attr']:.2f} | "
                   f"{r['p_unique_attr']:.3f}（{r['n_restricted']}） | {r['cos_c_same_rule']:+.2f} / {r['cos_c_same_attr']:+.2f} | "
                   f"{r['cos_cu_same_rule']:+.2f} / {r['cos_cu_same_attr']:+.2f} |")
    rmd.append("")
    pd.DataFrame(e5).to_csv(os.path.join(out, "e5_permutation.csv"), index=False)

# ---- lookup (continue the context row that starts with the query's last value) vs set completion ----
# Definitions: on progression targets, L1 = the query matrix has a context row
# starting with the query row's last value (lookup then gives the correct answer); disc = L1 items whose first-column
# completion (col0_other, one value) differs from the answer; DiD per target = mean(d | subset) - mean(d | no L1) with
# d = acc(vector) - acc(none), targets averaged with equal weight, items resampled within each subset.
def did_pairs(pairs):
    est = np.mean([np.mean(u) - np.mean(w) for u, w in pairs])
    bs = np.zeros(B)
    for u, w in pairs:
        u, w = np.asarray(u, float), np.asarray(w, float)
        bs += u[rv.integers(0, len(u), (B, len(u)))].mean(1) - w[rv.integers(0, len(w), (B, len(w)))].mean(1)
    bs /= len(pairs)
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


lk_rows = []
PROG = ["prog+1@size", "prog+1@color", "prog-1@size", "prog-1@color"]
LKG = {"dist3（3 个向量）": lambda t: ["fv:dist3@size", "fv:dist3@color", "fv:dist3@shape"],
       "dist3@shape": lambda t: ["fv:dist3@shape"],
       "d 相反的 progression": lambda t: ["fv:prog-1@size", "fv:prog-1@color"] if "+1" in t else ["fv:prog+1@size", "fv:prog+1@color"],
       "d 相同、另一属性的 progression": lambda t: [f"fv:{t.split('@')[0]}@{'color' if t.endswith('size') else 'size'}"]}
for m in have:
    d = SC.load_items(R[m]["dir"])
    for a in (1.0, 3.0):
        x = d[(d.split == "test") & ((d.alpha == a) | (d.cond == "none"))]
        r = {"model": m, "alpha": a}
        pairs = {k: {"disc": [], "L1": []} for k in LKG}
        lev_lk, lev_set, nn = [], [], []
        for t in PROG:
            xt = x[x.target == t]
            if xt.empty:
                continue
            A_ = xt.pivot_table(index="item", columns="cond", values="acc", aggfunc="first")
            T_ = xt.pivot_table(index="item", columns="cond", values="top_col", aggfunc="first").reindex(A_.index)
            ft = xt[xt.cond == "none"].set_index("item").reindex(A_.index)
            ans = ft.ans_col.to_numpy()
            L1 = ft.has_lookup.to_numpy().astype(bool)
            setans = np.array([int(v) if isinstance(v, str) and v and ";" not in v else (int(v) if isinstance(v, (int, np.integer, float)) and not pd.isna(v) else -9)
                               for v in ft.col0_other.to_numpy()])
            disc = L1 & (setans != ans)
            noL1 = ~L1
            nn.append((int(L1.sum()), int(disc.sum()), int(noL1.sum())))
            base = A_["none"].to_numpy()
            for k, fn in LKG.items():
                cs = [c for c in fn(t) if c in A_.columns]
                dd = A_[cs].mean(axis=1).to_numpy() - base
                pairs[k]["disc"].append((dd[disc], dd[noL1]))
                pairs[k]["L1"].append((dd[L1], dd[noL1]))
            d3 = [c for c in ("fv:dist3@size", "fv:dist3@color", "fv:dist3@shape") if c in T_]
            V = T_[d3].to_numpy()
            lev_lk.append((V[disc] == ans[disc, None]).mean())
            lev_set.append((V[disc] == setans[disc, None]).mean())
        r["n"] = tuple(np.sum(nn, 0)) if nn else (0, 0, 0)
        for k in LKG:
            r[k + " disc"] = did_pairs(pairs[k]["disc"])
            r[k + " L1"] = did_pairs(pairs[k]["L1"])
        r["lookup_answer"], r["set_answer"] = float(np.mean(lev_lk)), float(np.mean(lev_set))
        acc = x.pivot_table(index=["target", "item"], columns="cond", values="acc", aggfunc="first")
        top = x.pivot_table(index=["target", "item"], columns="cond", values="top_col", aggfunc="first")
        ftc = x[x.cond == "none"].set_index(["target", "item"])[["ctx_first0", "ctx_first1"]].reindex(acc.index)
        Cn = acc.index.get_level_values(0).str.startswith("const@")
        TC, cf = top[Cn], ftc.to_numpy()[Cn]
        in_cf = lambda col: np.mean([TC[col].to_numpy()[i] in cf[i] for i in range(len(TC))])
        d3c = [c for c in ("fv:dist3@size", "fv:dist3@color", "fv:dist3@shape") if c in TC]
        r["const_top_in_ctx_first_dist3"] = float(np.mean([in_cf(c) for c in d3c]))
        r["const_top_in_ctx_first_none"] = float(in_cf("none"))
        r["const_acc_dist3"] = float(acc[Cn][d3c].to_numpy().mean())
        lk_rows.append(r)
if lk_rows:
    rmd += ["## 查表还是补缺（非 dist3 题，全词表 top-1）", "",
            "“查表”= 找查询矩阵里以查询行末格开头的上下文行、取它的第二格；dist3 题（拉丁方）上它和“按集合补缺”永远给同一个答案。"
            "progression 题上，有这种行（L1）的题，查表给出的正是正确答案。disc = L1 里“补第一列”的答案和正确答案不同的题（两种做法在这里分得开）。"
            "差中差 = 每个目标上（disc 或全部 L1 的题上 向量 − 不注入）−（没有这种行的题上 向量 − 不注入），4 个目标等权，两组题分别 bootstrap"
            "。constant 题上看 dist3 向量把输出推到“另一行第一格”的比例。", "",
            "| 模型 | α | 题数（L1 / disc / 无） | 差中差 disc：dist3（3 个向量） | dist3@shape | d 相反的 progression | d 相同、另一属性 | 差中差 全部 L1：dist3（3 个向量） | disc 题上（dist3 向量）：查表答案 / 补第一列答案 | constant 题：输出另一行第一格（dist3 / 不注入） | constant 准确率（dist3） |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in lk_rows:
        n_ = r["n"]
        rmd.append(f"| {SHORT[r['model']]} | {r['alpha']:g} | {n_[0]} / {n_[1]} / {n_[2]} | {SC.fmt_ci(r['dist3（3 个向量） disc'])} | {SC.fmt_ci(r['dist3@shape disc'])} | "
                   f"{SC.fmt_ci(r['d 相反的 progression disc'])} | {SC.fmt_ci(r['d 相同、另一属性的 progression disc'])} | {SC.fmt_ci(r['dist3（3 个向量） L1'])} | "
                   f"{100 * r['lookup_answer']:.0f}% / {100 * r['set_answer']:.0f}% | {100 * r['const_top_in_ctx_first_dist3']:.0f}% / {100 * r['const_top_in_ctx_first_none']:.0f}% | "
                   f"{100 * r['const_acc_dist3']:.0f}% |")
    rmd.append("")
open(os.path.join(out, "review_tables.md"), "w").write("\n".join(rmd) + "\n")
print("review tables ->", os.path.join(out, "review_tables.md"))
