"""E-B statistics (CPU): missing-element task vs dist3.  python stats_eb.py -> results/EB_summary.{csv,md}
Items solved in full context only; accuracy = answer is the top digit and the top-1 token is a digit. For every target
and every transferred vector: paired difference to the best other-rule vector (constant / progression / copy, chosen on
the same items: conservative), to the mean of the random-head vectors, and to no injection; bootstrap CI, exact sign test."""
import json
import os

import numpy as np
import pandas as pd

from stats_common import MODELS, RES, SHORT, add_metrics, boot_mean, ci, fp, pct, sign_p

OTHER = ["fv:constant", "fv:progression", "fv:copy"]
PLAN = [  # (target, variant, own vector, transferred vectors)
    ("distribute_three", "corrupted", "fv:distribute_three", ["fv:missing", "fv:perm3"]),
    ("missing", "corrupted", "fv:missing", ["fv:distribute_three", "fv:perm3"]),
    ("missing", "zero", "fv:missing", ["fv:distribute_three", "fv:perm3"]),
    ("perm3", "corrupted", "fv:perm3", ["fv:distribute_three", "fv:missing"]),
]
rows, acc_rows = [], []
md = ["# E-B：补缺任务和 dist3 的交叉注入（`stats_eb.py` 生成）", ""]
beh = []
for m in MODELS:
    f = os.path.join(RES, m, "EB_behavior", "behavior.csv")
    if os.path.exists(f):
        b = pd.read_csv(f)
        b["model"] = SHORT[m]
        beh.append(b)
if beh:
    b = pd.concat(beh)
    md += ["## 行为：三种写法 × K（完整 / 打乱 / 零示例准确率，各 200 题）", "", "| 任务 | K | " + " | ".join(b.model.unique()) + " |", "|---|---|" + "---|" * b.model.nunique()]
    for (t, k), g in b.groupby(["task", "K"], sort=False):
        g = g.set_index("model")
        md.append(f"| {t} | {k} | " + " | ".join(f"{pct(g.loc[x, 'full'])} / {pct(g.loc[x, 'corrupted'])} / {pct(g.loc[x, 'zero'])}" if x in g.index else "–" for x in b.model.unique()) + " |")
    mis = b[b.task.str.startswith("missing")]
    sel = mis.groupby(["task", "K"]).agg(min_full=("full", "min"), gap=("full", "mean"), cor=("corrupted", "mean"))
    sel["gap"] = sel.gap - sel.cor
    sel = sel.sort_values(["min_full", "gap"], ascending=False)
    md += ["", "按事先定的选法（各模型完整上下文准确率的最小值最高；并列取“完整 − 打乱”平均差更大的）排序：", ""]
    md += [f"- {t} K={k}：最小完整准确率 {pct(r.min_full)}，完整 − 打乱 {100 * r.gap:+.0f}" for (t, k), r in sel.iterrows()]
    md.append("")
for m in MODELS:
    f = os.path.join(RES, m, "EB_missing", "items.csv.gz")
    if not os.path.exists(f):
        continue
    df = add_metrics(pd.read_csv(f))
    meta = json.load(open(os.path.join(RES, m, "EB_missing", "meta.json")))
    sw = pd.read_csv(os.path.join(RES, m, "EB_missing", "layer_sweep.csv"))
    gate = {t: (g.valid_acc.max() - g.base.iloc[0], g.base.iloc[0], g.valid_acc.max()) for t, g in sw.groupby("task")}
    md += [f"## {SHORT[m]}", "",
           f"写法 {meta['args']['fmt']}，K={meta['args']['K']}；注入层：" + "，".join(f"{k} {v}" for k, v in meta["best_layer"].items()) +
           f"；valid 上自己向量的提升：" + "，".join(f"{t} {100 * b_:.0f}% → {100 * c_:.0f}%（{100 * a_:+.0f}）" for t, (a_, b_, c_) in gate.items()) +
           f"；valid 完整上下文准确率 {meta['valid_full_acc']}；前 10 个头的 Jaccard：missing|dist3 = {meta['jaccard'].get('distribute_three|missing', float('nan')):.2f}，"
           f"perm3|dist3 = {meta['jaccard'].get('distribute_three|perm3', float('nan')):.2f}，missing|perm3 = {meta['jaccard'].get('missing|perm3', float('nan')):.2f}；"
           f"用时 {meta['elapsed_s'] / 60:.0f} 分钟，{meta['gpu']} 号卡。", ""]
    for alpha in sorted(a for a in df.alpha.unique() if a > 0):
        md += [f"**α={alpha:g}**", "",
               "| 目标（条件） | n | 不注入 | 自己的向量 | 注入的向量 | 准确率 | 其他规则最高（是哪个） | 随机头 | − 其他规则最高 | p | − 随机头 | p | − 不注入 | 占自己向量恢复量的比例 | 注在目标层时 |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for tgt, var, own, trans in PLAN:
            g = df[(df.target == tgt) & (df.variant == var) & df.full_correct.astype(bool) & ((df.alpha == alpha) | (df.cond == "none"))]
            if g.empty:
                continue
            C = g.pivot_table(index="item", columns="cond", values="correct", aggfunc="first").astype(float)
            Mg = g.pivot_table(index="item", columns="cond", values="margin", aggfunc="first")
            for c in C.columns:
                acc_rows.append({"model": m, "target": tgt, "variant": var, "alpha": alpha, "cond": c, "n": len(C), "acc": C[c].mean(), "margin": Mg[c].mean()})
            oth = [c for c in OTHER if c in C]
            best = max(oth, key=lambda c: C[c].mean())
            rnd = C[[c for c in C.columns if c.startswith("random")]].mean(axis=1)
            for v in trans:
                if v not in C:
                    continue
                a1 = boot_mean((C[v] - C[best]).values, m, tgt, var, alpha, v, "best")
                a2 = boot_mean((C[v] - rnd).values, m, tgt, var, alpha, v, "rnd")
                a3 = boot_mean((C[v] - C["none"]).values, m, tgt, var, alpha, v, "none")
                frac = (C[v].mean() - C["none"].mean()) / (C[own].mean() - C["none"].mean()) if C[own].mean() - C["none"].mean() > 0.05 else np.nan
                vt = v.replace("fv:", "fvT:")
                r = {"model": m, "target": tgt, "variant": var, "alpha": alpha, "vector": v, "n": len(C), "none": C["none"].mean(), "own": C[own].mean(),
                     "acc": C[v].mean(), "best_other": best, "best": C[best].mean(), "random": rnd.mean(),
                     "d_best": a1[0], "d_best_lo": a1[1], "d_best_hi": a1[2], "p_best": sign_p((C[v] - C[best]).values),
                     "d_rand": a2[0], "d_rand_lo": a2[1], "d_rand_hi": a2[2], "p_rand": sign_p((C[v] - rnd).values),
                     "d_none": a3[0], "d_none_lo": a3[1], "d_none_hi": a3[2], "p_none": sign_p((C[v] - C["none"]).values),
                     "frac_of_own": frac, "acc_at_target_layer": C[vt].mean() if vt in C else np.nan,
                     "gate_own": gate.get(tgt if tgt != "distribute_three" else "", (np.nan,))[0]}
                rows.append(r)
                md.append(f"| {tgt}（{var}） | {r['n']} | {pct(r['none'])} | {pct(r['own'])} | {v[3:]} | {pct(r['acc'])} | {pct(r['best'])}（{best[3:]}） | {pct(r['random'])} | "
                          f"{ci(*a1)} | {fp(r['p_best'])} | {ci(*a2)} | {fp(r['p_rand'])} | {ci(*a3)} | {'–' if frac != frac else f'{100 * frac:.0f}%'} | {pct(r['acc_at_target_layer'])} |")
        md.append("")
pd.DataFrame(rows).to_csv(os.path.join(RES, "EB_summary.csv"), index=False)
pd.DataFrame(acc_rows).to_csv(os.path.join(RES, "EB_all_conditions.csv"), index=False)
open(os.path.join(RES, "EB_summary.md"), "w").write("\n".join(md))
print("\n".join(md)[:4000])
