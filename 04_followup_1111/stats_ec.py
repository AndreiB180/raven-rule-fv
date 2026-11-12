"""E-C statistics (CPU): +k-only vectors on the 100 ambiguous items.  python stats_ec.py -> results/EC_summary.{csv,md}
Share of items answered with the progression answer (a+3d), Wilson interval; exact McNemar of add_plus against each
control on the same items. Primary (fixed in advance): corrupted context, alpha = 3, add_plus vs rand_plus."""
import json
import os

import numpy as np
import pandas as pd

from stats_common import MODELS, RES, SHORT, fp, pct, sign_p, wilson

rows, md = [], ["# E-C：只从 +k 任务提取的向量做歧义题移植（`stats_ec.py` 生成）", ""]
for m in MODELS:
    f = os.path.join(RES, m, "EC_transplant_plus", "items.csv.gz")
    if not os.path.exists(f):
        continue
    df = pd.read_csv(f)
    meta = json.load(open(os.path.join(RES, m, "EC_transplant_plus", "meta.json")))
    df["prog"] = (df.follow == "prog").astype(int)
    df["d3"] = (df.follow == "dist3").astype(int)
    oth = df[df.intervention.str.startswith("add_plus_o")]
    # best wrong-step vector: chosen per (context, alpha) as the k' with the highest rate over items with that k' available
    for (ctx, a), g in df.groupby(["context", "alpha"]):
        P = g.pivot_table(index="item", columns="intervention", values="prog", aggfunc="first")
        D3 = g.pivot_table(index="item", columns="intervention", values="d3", aggfunc="first")
        ocols = [c for c in P.columns if c.startswith("add_plus_o")]
        if ocols:
            P["add_plus_other_mean"] = P[ocols].mean(axis=1)          # mean over the three wrong steps (per item)
            P["add_plus_other_any"] = P[ocols].max(axis=1)            # any wrong-step vector gives a+3d
        for iv in P.columns:
            x = P[iv].dropna()
            k, n = x.sum(), len(x)
            lo, hi = wilson(k, n) if float(k).is_integer() else (np.nan, np.nan)
            r = {"model": m, "context": ctx, "alpha": a, "intervention": iv, "n": n, "rate_prog": k / n, "lo": lo, "hi": hi,
                 "rate_dist3": D3[iv].mean() if iv in D3 else np.nan}
            if "add_plus" in P and iv != "add_plus" and a > 0:
                r["p_vs_add_plus"] = sign_p((P["add_plus"] - P[iv]).dropna().values)
                r["diff_add_plus_minus"] = (P["add_plus"] - P[iv]).mean()
            rows.append(r)
out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, "EC_summary.csv"), index=False)


def cell(o, ctx, a, iv, p=False):
    r = o[(o.context == ctx) & (o.alpha == a) & (o.intervention == iv)]
    if r.empty:
        return "–"
    r = r.iloc[0]
    s = f"{pct(r.rate_prog)}" + (f" [{100 * r.lo:.0f}, {100 * r.hi:.0f}]" if r.lo == r.lo else "")
    if p and r.get("p_vs_add_plus") == r.get("p_vs_add_plus"):
        s += f"，p {fp(r.p_vs_add_plus)}"
    return s


IVS = [("add_plus", "v_plus,k=d"), ("rand_plus", "同范数随机方向"), ("add_plus_other_mean", "k′≠d 的 v_plus（三个平均）"),
       ("add_plus_other_any", "k′≠d 任一个推出 a+3d"), ("add_prog", "v_prog,d（矩阵题提的，原实验）"), ("random", "原实验的随机方向"),
       ("rand_d3norm", "|v_dist3| 范数随机方向（dist3 层）")]
md += ["## 主表：打乱上下文，α=3，答 a+3d 的比例 [Wilson 95%]；p = 和 v_plus,k=d 逐题配对的精确 McNemar", "",
       "| 干预 | " + " | ".join(SHORT[m] for m in out.model.unique()) + " |", "|---|" + "---|" * out.model.nunique()]
for iv, name in IVS:
    md.append(f"| {name} | " + " | ".join(cell(out[out.model == m], "corrupted", 3.0, iv, p=True) for m in out.model.unique()) + " |")
md += ["| 不干预 | " + " | ".join(cell(out[out.model == m], "corrupted", 0.0, "none") for m in out.model.unique()) + " |", ""]
md += ["## 头内容替换对照（同一组头，α=0 即直接替换 / α=2），答 a+3d 的比例", "",
       "| 上下文 | 替换内容 | " + " | ".join(SHORT[m] for m in out.model.unique()) + " |", "|---|---|" + "---|" * out.model.nunique()]
for ctx in ("corrupted", "full_K0", "full_K2"):
    for iv, name in (("swap", "prog,d 均值（原实验）"), ("swap_const", "constant 均值（原实验）"), ("swap_copy", "copy 均值"),
                     ("swap_allmean", "全部任务均值"), ("swap_rand", "随机头换 prog,d 均值（原实验）")):
        md.append(f"| {ctx} | {name} | " + " | ".join(f"{cell(out[out.model == m], ctx, 0.0, iv)} / {cell(out[out.model == m], ctx, 2.0, iv)}"
                                                      for m in out.model.unique()) + " |")
md.append("")
md += ["## 附表：α 网格，答 a+3d 的比例（%）", ""]
for m in out.model.unique():
    o = out[out.model == m]
    meta = json.load(open(os.path.join(RES, m, "EC_transplant_plus", "meta.json")))
    md += [f"### {SHORT[m]}", "",
           f"重放题目和旧 items.json 一致：{meta['check']['replay_identical']}；和旧 transplant_items.csv 比（{meta['check']['rows_compared']} 行）："
           f"top-1 相同 {meta['check']['top1_equal']:.4f}，概率最大差 {meta['check']['max_abs_dp']:.3g}。"
           f"注入层 plus {meta['layers']['plus']}，prog {meta['layers']['prog']}，dist3 {meta['layers']['dist3']}；用时 {meta['elapsed_s'] / 60:.0f} 分钟，{meta['gpu']} 号卡。", ""]
    for ctx in ("corrupted", "full_K0", "full_K2"):
        al = sorted(a for a in o.alpha.unique() if a > 0)
        md += [f"**{ctx}**（不干预 {cell(o, ctx, 0.0, 'none')}）", "", "| 干预 | " + " | ".join(f"α={a:g}" for a in al) + " |", "|---|" + "---|" * len(al)]
        for iv, name in IVS + [("swap", "swap"), ("swap_const", "swap_const"), ("swap_copy", "swap_copy"), ("swap_allmean", "swap_allmean"), ("swap_rand", "swap_rand")]:
            vals = []
            for a in al:
                r = o[(o.context == ctx) & (o.alpha == a) & (o.intervention == iv)]
                vals.append("–" if r.empty else f"{100 * r.rate_prog.iloc[0]:.0f}")
            md.append(f"| {name} | " + " | ".join(vals) + " |")
        md.append("")
open(os.path.join(RES, "EC_summary.md"), "w").write("\n".join(md))
print(out[(out.context == "corrupted") & (out.alpha == 3)].pivot(index="intervention", columns="model", values="rate_prog").round(2))
