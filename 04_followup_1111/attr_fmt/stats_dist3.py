"""dist3 summary of phase 2 (the cells the pre-registered table counts as evidence) and the 11/10 review additions:
python stats_dist3.py <results root> <out dir> [run name, default main]

Groups (per model, split, gate, alpha, metric):
  same domain    dist3@size <- dist3@color and dist3@color <- dist3@size
  digit -> shape dist3@shape <- dist3@size, dist3@color      shape -> digit   dist3@size / dist3@color <- dist3@shape
  swapped order  E3b items (size and color exchanged in the cell): same-name and same-slot dist3 vectors
Each: same-rule-other-attribute (sources averaged within a target) minus the best other-rule same-attribute vector on
the same items (sorted candidate order, so ties are broken the same way in every run), targets pooled with equal weight,
bootstrap CI stratified by target, exact sign test on the item differences; diagonal - same rule; same rule - no
injection; for digit -> shape also same rule - the best other-rule vector extracted on the same source attributes;
the share of non-candidate top-1 tokens under the same-rule vectors; same rule - random heads (mean of the three draws) and
same rule - same-norm random direction (simple items only; the controls were not run on the other splits).
Splits: test (simple items) and test_multi (multi-rule items). Metrics: dom_acc (answer strictly first among the
target attribute's candidates; main), acc (full-vocabulary top-1), dom_tie (ties share credit 1/k).
Extra sections: progression +-1 and constant against the best other-rule vector; cue-row sensitivity (items without cue
rows); exploratory shape -> digit cells for targets that failed the gate (32B).
Writes dist3_summary.md / .csv, rules_bestor.csv, cue_sensitivity.csv, explore_shape_to_digit.csv.
"""
import os
import sys
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attr_stats_common import A, fmt_ci, fmt_p, gate_gain, load_items, sign_p, strat  # noqa: E402

root, out = sys.argv[1], sys.argv[2]
RUN = sys.argv[3] if len(sys.argv) > 3 else "main"
os.makedirs(out, exist_ok=True)
MODELS = ["Qwen2.5-3B", "Qwen2.5-7B", "Qwen2.5-14B", "Qwen2.5-32B", "Meta-Llama-3.1-8B"]
SHORT = {"Qwen2.5-3B": "Qwen 3B", "Qwen2.5-7B": "Qwen 7B", "Qwen2.5-14B": "Qwen 14B", "Qwen2.5-32B": "Qwen 32B",
         "Meta-Llama-3.1-8B": "Llama 8B"}
GATE = 0.20


def rng_for(*parts):
    """One generator per cell and statistic, so an interval does not move when other analyses are added."""
    return np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()))


def rk(t):
    return t.split("@")[0]


def at(t):
    return t.split("@")[1]


def table(df, split, t, alpha, metric):
    x = df[(df.split == split) & (df.target == t) & ((df.alpha == alpha) | (df.cond == "none"))]
    C = x.pivot_table(index="item", columns="cond", values=metric, aggfunc="first").dropna()
    T = x.pivot_table(index="item", columns="cond", values="top_col", aggfunc="first").reindex(C.index)
    return C, T


def best_other(C, t, keep, attrs=None):
    """Best vector of another rule (rule key differs from the target's) extracted on `attrs` (default: the target's
    attribute), chosen on these items; candidates in sorted order (ties broken the same way every time)."""
    attrs = attrs or [at(t)]
    c = [f"fv:{s}" for s in sorted(keep) if at(s) in attrs and rk(s) != rk(t) and f"fv:{s}" in C]
    return max(c, key=lambda x: C[x].mean()) if c else None


def group_row(df, split, alpha, metric, keep, pairs, swapped=None, same_source=False, item_filter=None, tag=()):
    dl, dg, dn, ds, dr, dd, lv, nc, nt, names = [], [], [], [], [], [], [], [], 0, []
    for t, srcs in pairs:
        if t not in keep:
            continue
        srcs = [s for s in srcs if s in keep]
        C, T = table(df, "test_swap" if swapped else split, t, alpha, metric)
        if item_filter is not None:
            ok = item_filter(df, "test_swap" if swapped else split, t)
            C, T = C.loc[C.index.intersection(ok)], T.loc[T.index.intersection(ok)]
        cs = [f"fv:{s}" for s in srcs if f"fv:{s}" in C]
        b = best_other(C, t, keep)
        if not cs or b is None or C.empty:
            continue
        v = C[cs].mean(axis=1)
        dl.append((v - C[b]).values)
        dn.append((v - C["none"]).values)
        if not swapped and f"fv:{t}" in C:
            dg.append((C[f"fv:{t}"] - v).values)
        rh = [c for c in ("random0", "random1", "random2") if c in C]
        if rh:
            dr.append((v - C[rh].mean(axis=1)).values)
        if "randdir" in C:
            dd.append((v - C["randdir"]).values)
        if same_source:
            b2 = best_other(C, t, keep, attrs=sorted({at(s) for s in srcs}))
            if b2 is not None:
                ds.append((v - C[b2]).values)
        lv.append((C["none"].mean(), C[f"fv:{t}"].mean() if f"fv:{t}" in C and not swapped else np.nan, v.mean(), C[b].mean()))
        nc.append(float((T[cs] < 0).to_numpy().mean()))
        names.append(b[3:])
        nt += 1
    if not dl:
        return None
    lv = np.array(lv)
    r = {"n_targets": nt, "n_items": int(sum(len(x) for x in dl)), "none": np.nanmean(lv[:, 0]),
         "diag": np.nanmean(lv[:, 1]) if not np.all(np.isnan(lv[:, 1])) else np.nan, "same_rule": lv[:, 2].mean(),
         "best_other_rule": lv[:, 3].mean(), "best_other_names": ";".join(names), "noncand_same_rule": float(np.mean(nc))}
    for key, lst in (("diff", dl), ("vs_none", dn), ("diag_minus", dg), ("vs_same_source", ds), ("vs_random_heads", dr),
                     ("vs_random_dir", dd)):
        ci = strat(lst, rng_for(*tag, key)) if lst else (np.nan, np.nan, np.nan)
        r[key], r[key + "_lo"], r[key + "_hi"] = ci
    r["p"] = sign_p(np.concatenate(dl))
    return r


GROUPS = {"same domain": ([("dist3@size", ["dist3@color"]), ("dist3@color", ["dist3@size"])], False, False),
          "digit -> shape": ([("dist3@shape", ["dist3@size", "dist3@color"])], False, True),
          "shape -> digit": ([("dist3@size", ["dist3@shape"]), ("dist3@color", ["dist3@shape"])], False, False),
          "swapped: same-name": ([("dist3@size", ["dist3@size"]), ("dist3@color", ["dist3@color"])], True, False),
          "swapped: same-slot": ([("dist3@size", ["dist3@color"]), ("dist3@color", ["dist3@size"])], True, False)}
RULE_GROUPS = {"prog+1 same domain": [("prog+1@size", ["prog+1@color"]), ("prog+1@color", ["prog+1@size"])],
               "prog-1 same domain": [("prog-1@size", ["prog-1@color"]), ("prog-1@color", ["prog-1@size"])],
               "const same domain": [("const@size", ["const@color"]), ("const@color", ["const@size"])],
               "const digit -> shape (copy, not evidence)": [("const@shape", ["const@size", "const@color"])]}


def no_cue(df, split, t):
    x = df[(df.split == split) & (df.target == t) & (df.cond == "none")]
    return pd.Index(x[x.n_cue == 0].item.unique())


rows, rule_rows, cue_rows, explore = [], [], [], []
for m in MODELS:
    run = os.path.join(root, m, RUN)
    if not os.path.exists(os.path.join(run, "items.csv.gz")):
        continue
    df = load_items(run)
    gain = gate_gain(run)
    tasks = sorted(set(df.target))
    alphas = sorted(a for a in df.alpha.unique() if a > 0)
    for gate_name, keep in (("gated", {t for t in tasks if gain.get(t, 0) >= GATE}), ("all", set(tasks))):
        for split in ("test", "test_multi"):
            for alpha in alphas:
                for metric in ("dom_acc", "acc", "dom_tie"):
                    for g, (pairs, sw, ss) in GROUPS.items():
                        if sw and split != "test":
                            continue
                        r = group_row(df, split, alpha, metric, keep, pairs, swapped=sw, same_source=ss,
                                      tag=(m, gate_name, split, alpha, metric, g))
                        if r:
                            rows.append({"model": m, "gate": gate_name, "split": split, "alpha": alpha, "metric": metric, "group": g, **r})
                    if split == "test" and metric == "dom_acc":
                        for g, pairs in RULE_GROUPS.items():
                            r = group_row(df, split, alpha, metric, keep, pairs, tag=(m, gate_name, split, alpha, metric, g))
                            if r:
                                rule_rows.append({"model": m, "gate": gate_name, "alpha": alpha, "group": g, **r})
        # cue sensitivity: all items vs items without cue rows (simple items, alpha 1, main metric)
        for g, (pairs, sw, ss) in list(GROUPS.items()) + [(k, (v, False, False)) for k, v in RULE_GROUPS.items()]:
            for flt_name, flt in (("all items", None), ("no cue row", no_cue)):
                r = group_row(df, "test", 1.0, "dom_acc", keep, pairs, swapped=sw, same_source=ss, item_filter=flt,
                              tag=(m, gate_name, "test", 1.0, "dom_acc", g) + (() if flt is None else ("no cue",)))
                if r:
                    cue_rows.append({"model": m, "gate": gate_name, "group": g, "items": flt_name, **r})
    # exploratory: shape -> digit dist3 when the digit targets failed the gate but dist3@shape passed (32B)
    if gain.get("dist3@shape", 0) >= GATE:
        for alpha in alphas:
            for t in ("dist3@size", "dist3@color"):
                if gain.get(t, 0) >= GATE:
                    continue
                C, _ = table(df, "test", t, alpha, "dom_acc")
                if "fv:dist3@shape" not in C:
                    continue
                explore.append({"model": m, "alpha": alpha, "target": t, "n": len(C), "none": C["none"].mean(),
                                "dist3@shape": C["fv:dist3@shape"].mean(), "const@shape": C["fv:const@shape"].mean()
                                if "fv:const@shape" in C else np.nan, "diff": (C["fv:dist3@shape"] - C["none"]).values})
R = pd.DataFrame(rows)
R.to_csv(os.path.join(out, "dist3_summary.csv"), index=False)
RR = pd.DataFrame(rule_rows)
RR.to_csv(os.path.join(out, "rules_bestor.csv"), index=False)
CR = pd.DataFrame(cue_rows)
CR.to_csv(os.path.join(out, "cue_sensitivity.csv"), index=False)

GZ = {"same domain": "同值域（size↔color）", "digit -> shape": "跨值域：数字→形状", "shape -> digit": "跨值域：形状→数字",
      "swapped: same-name": "换序：同名", "swapped: same-slot": "换序：同位"}
MET = {"dom_acc": "值域内准确率", "acc": "全词表 top-1", "dom_tie": "值域内准确率（平局按 1/k）"}


def ci_of(r, key):
    return fmt_ci((r[key], r[key + "_lo"], r[key + "_hi"]))


md = ["# dist3 的跨属性迁移（判读表里算证据的格子）和 11/10 复核补的分析", "",
      "由 `stats_dist3.py` 生成（`attr_stats_common.py` 读数据）。差 = 同规则异属性的向量（多个来源先平均）− 同一批题上最好的异规则同属性向量"
      "（候选按名字排序后挑，并列时每次挑同一个）；逐题配对，目标等权，区间按目标分层 bootstrap，p 是精确符号检验（未校正）。"
      "“对不注入”= 同规则 − 不注入；“对同来源异规则”（只有数字→形状）= 同规则 − 从同一数字属性提取的最好的异规则向量。"
      "“非候选”= 同规则向量注入后 top-1 不是任何候选值（数字或形状词）的比例。“对随机头”= 同规则 − 三组随机头的平均，"
      "“对随机方向”= 同规则 − 和目标自己的向量同层、同范数的随机方向（这两个对照只在简单题上跑过）。"
      "筛后 = 只用自己的向量在 valid 选层时提升 ≥ 20 个百分点的任务。", ""]
for split in ("test", "test_multi"):
    for gate_name in ("gated", "all"):
        for metric in ("dom_acc", "acc", "dom_tie"):
            sub = R[(R.split == split) & (R.gate == gate_name) & (R.metric == metric)] if len(R) else R
            if sub.empty:
                continue
            md += [f"## {'简单题' if split == 'test' else '多规则题'} · {'筛后' if gate_name == 'gated' else '筛前'} · {MET[metric]}", "",
                   "| 模型 | α | 组 | 目标数 | 题数 | 不注入 | 对角线 | 同规则 | 最好的异规则 | 差 [95% 区间] | p | 对角线 − 同规则 | 对不注入 | 对同来源异规则 | 非候选 | 对随机头 | 对随机方向 |",
                   "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in sub.to_dict("records"):
                dg = "–" if np.isnan(r["diag"]) else f"{100 * r['diag']:.0f}%"
                md.append(f"| {SHORT[r['model']]} | {r['alpha']:g} | {GZ[r['group']]} | {r['n_targets']} | {r['n_items']} | {100 * r['none']:.0f}% | {dg} | "
                          f"{100 * r['same_rule']:.0f}% | {100 * r['best_other_rule']:.0f}% | {ci_of(r, 'diff')} | {fmt_p(r['p'])} | {ci_of(r, 'diag_minus')} | "
                          f"{ci_of(r, 'vs_none')} | {ci_of(r, 'vs_same_source')} | {100 * r['noncand_same_rule']:.0f}% | "
                          f"{ci_of(r, 'vs_random_heads')} | {ci_of(r, 'vs_random_dir')} |")
            md.append("")
md += ["## progression ±1 和 constant：对同一批题上最好的异规则（简单题，值域内准确率）", "",
       "| 模型 | 筛选 | α | 组 | 目标数 | 不注入 | 对角线 | 同规则 | 最好的异规则（是哪个） | 差 [95% 区间] | p | 对角线 − 同规则 |",
       "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in RR.to_dict("records") if len(RR) else []:
    dg = "–" if np.isnan(r["diag"]) else f"{100 * r['diag']:.0f}%"
    md.append(f"| {SHORT[r['model']]} | {'筛后' if r['gate'] == 'gated' else '筛前'} | {r['alpha']:g} | {r['group']} | {r['n_targets']} | {100 * r['none']:.0f}% | {dg} | "
              f"{100 * r['same_rule']:.0f}% | {100 * r['best_other_rule']:.0f}%（{r['best_other_names']}） | {ci_of(r, 'diff')} | {fmt_p(r['p'])} | {ci_of(r, 'diag_minus')} |")
md += ["", "## 提示行敏感性（简单题，α=1，值域内准确率）", "",
       "“无提示行”= 只用示例里没有“前两格等于查询行”的行的题。", "",
       "| 模型 | 筛选 | 组 | 题目 | 题数 | 不注入 | 同规则 | 差 [95% 区间] | 对角线 − 同规则 |", "|---|---|---|---|---|---|---|---|---|"]
for r in CR.to_dict("records") if len(CR) else []:
    md.append(f"| {SHORT[r['model']]} | {'筛后' if r['gate'] == 'gated' else '筛前'} | {GZ.get(r['group'], r['group'])} | {r['items']} | {r['n_items']} | "
              f"{100 * r['none']:.0f}% | {100 * r['same_rule']:.0f}% | {ci_of(r, 'diff')} | {ci_of(r, 'diag_minus')} |")
if explore:
    md += ["", "## 探索格：dist3@shape 注入没过门槛的数字 dist3 目标（筛前，简单题，值域内准确率）", "",
           "| 模型 | α | 目标 | 题数 | 不注入 | dist3@shape | const@shape（同为形状向量） | dist3@shape − 不注入 |", "|---|---|---|---|---|---|---|---|"]
    ex_rows = []
    for e in explore:
        ci = strat([e["diff"]], rng_for(e["model"], e["alpha"], e["target"], "explore"))
        ex_rows.append({k: v for k, v in e.items() if k != "diff"} | {"diff": ci[0], "lo": ci[1], "hi": ci[2]})
        md.append(f"| {SHORT[e['model']]} | {e['alpha']:g} | {e['target']} | {e['n']} | {100 * e['none']:.0f}% | {100 * e['dist3@shape']:.0f}% | "
                  f"{100 * e['const@shape']:.0f}% | {fmt_ci(ci)} |")
    for m in sorted({e["model"] for e in explore}):
        for alpha in sorted({e["alpha"] for e in explore if e["model"] == m}):
            ds = [e["diff"] for e in explore if e["model"] == m and e["alpha"] == alpha]
            ci = strat(ds, rng_for(m, alpha, "explore pooled"))
            md.append(f"| {SHORT[m]} | {alpha:g} | 两个目标等权 | {sum(len(x) for x in ds)} | | | | {fmt_ci(ci)} |")
    pd.DataFrame(ex_rows).to_csv(os.path.join(out, "explore_shape_to_digit.csv"), index=False)
open(os.path.join(out, "dist3_summary.md"), "w").write("\n".join(md) + "\n")
print("models:", sorted(set(R.model)) if len(R) else [], "->", out)
