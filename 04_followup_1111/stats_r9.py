"""R9 statistics (CPU): set completion vs the first-column reading.  python stats_r9.py -> results/R9_summary.md, R9_*.csv
Also R9b (post hoc): top-1 distribution on the R4 constructions A and C from R14_eb_layers/items.csv.gz."""
import os

import numpy as np
import pandas as pd

from stats_common import LP, MODELS, RES, SHORT, add_metrics, boot_mean, ci, fp, pct, sign_p

md = ["# R9：补集合 对 首列读法（`stats_r9.py` 生成）", ""]
rows, cats, split = [], [], []
OTH = ["v_constant@L*", "v_progression@L*", "v_copy@L*"]
for m in MODELS:
    f = os.path.join(RES, m, "R9_firstcol", "items.csv.gz")
    if not os.path.exists(f):
        continue
    df = pd.read_csv(f, dtype={"matrix": str})
    df["set"] = (df.top_cat == "set").astype(float)
    for kind, g in df.groupby("construction", sort=False):
        full = g[g.cond == "clean_full"].full_correct.mean()
        g = g[g.full_correct.astype(bool) & (g.cond != "clean_full")]
        C = g.pivot(index="item", columns="cond", values="set")
        best = max([c for c in OTH if c in C], key=lambda c: C[c].mean())
        a = boot_mean((C["v_dist3"] - C[best]).values, m, kind, "b")
        b = boot_mean((C["v_dist3"] - C["random_dir"]).values, m, kind, "r")
        c_ = boot_mean((C["v_dist3"] - C["none"]).values, m, kind, "n")
        rows.append({"model": m, "construction": kind, "n": len(C), "full_acc": full, "none": C["none"].mean(), "v_dist3": C["v_dist3"].mean(), "best_other": best,
                     "best": C[best].mean(), "random_dir": C["random_dir"].mean(), "v_perm3": C["v_perm3"].mean(),
                     "d_best": a[0], "lo_best": a[1], "hi_best": a[2], "p_best": sign_p((C["v_dist3"] - C[best]).values),
                     "d_rand": b[0], "lo_rand": b[1], "hi_rand": b[2], "p_rand": sign_p((C["v_dist3"] - C["random_dir"]).values),
                     "gain": c_[0], "lo_gain": c_[1], "hi_gain": c_[2]})
        for cond, x in g.groupby("cond", sort=False):
            vc = x.top_cat.value_counts(normalize=True)
            e = {"model": m, "construction": kind, "cond": cond, "n": len(x), **{k: float(vc.get(k, 0.0)) for k in ("set", "q0", "q1", "other", "non_digit")}}
            if kind == "D3":      # share of top-1 equal to the value the last-key lookup gives from the first matching row
                pred = x.lp0 * 0
                top = x[LP].to_numpy().argmax(1)
                e["eq_lookup_last_1st"] = float(((top == x.r_lookup_last_1st.values) & x.top_is_digit.values).mean())
            cats.append(e)
        if kind == "D3":
            x = g[g.cond == "v_dist3"].set_index("item")
            z_first = x.r_lookup_last_1st == x.answer
            n_ = g[g.cond == "none"].set_index("item")
            d = boot_mean(np.r_[x.set[z_first].values, []], m, "zf")
            a1, a0 = x.set[z_first].mean(), x.set[~z_first].mean()
            r = np.random.default_rng(0)
            bs = [x.set[z_first].sample(frac=1, replace=True, random_state=int(r.integers(1 << 30))).mean() - x.set[~z_first].sample(frac=1, replace=True, random_state=int(r.integers(1 << 30))).mean() for _ in range(2000)]
            split.append({"model": m, "n_z_first": int(z_first.sum()), "n_x_first": int((~z_first).sum()), "set_z_first": a1, "set_x_first": a0, "diff": a1 - a0,
                          "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "none_z_first": n_.set[z_first].mean(), "none_x_first": n_.set[~z_first].mean()})
R, Cc, Sp = pd.DataFrame(rows), pd.DataFrame(cats), pd.DataFrame(split)
R.to_csv(os.path.join(RES, "R9_main.csv"), index=False)
Cc.to_csv(os.path.join(RES, "R9_top1_categories.csv"), index=False)
Sp.to_csv(os.path.join(RES, "R9_lookup_split.csv"), index=False)
# recovery on R4 construction C for the "half" criterion
r4 = pd.read_csv(os.path.join(RES, "R4_perm3_constructions.csv"))
r4c = {r.model: r.acc - r.none for r in r4[(r4.target == "perm3C") & (r4.vector == "distribute_three")].itertuples()}
md += ["## 主表：打乱上下文，α=1，top-1 是补集合答案 z 的比例（只算完整上下文答对的题）", "",
       "| 构造 | 模型 | n（完整上下文准确率） | 不注入 | v_dist3 | 同层其他规则最高 | 同范数随机方向 | v_dist3 − 其他规则最高 [95%]，p | v_dist3 − 随机方向 [95%]，p | 恢复量（− 不注入） | R4 构造 C 上的恢复量 | v_perm3（参照） |",
       "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in R.sort_values("construction", ascending=False).itertuples():
    md.append(f"| {r.construction} | {SHORT[r.model]} | {r.n}（{pct(r.full_acc)}） | {pct(r.none)} | {pct(r.v_dist3)} | {pct(r.best)}（{r.best_other[2:-3]}） | {pct(r.random_dir)} | "
              f"{ci(r.d_best, r.lo_best, r.hi_best)}，p {fp(r.p_best)} | {ci(r.d_rand, r.lo_rand, r.hi_rand)}，p {fp(r.p_rand)} | {ci(r.gain, r.lo_gain, r.hi_gain)} | {100 * r4c[r.model]:+.0f} | {pct(r.v_perm3)} |")
md += ["", "## top-1 落在哪（%）：补集合答案 z / 查询行首格 x / 查询行第二格 y / 其他数字 / 非数字", "", "| 构造 | 模型 | 不注入 | v_dist3 | 同层 progression | 同层 constant | 同层 copy | 随机方向 | v_perm3 |", "|---|---|---|---|---|---|---|---|---|"]
for kind in ("D3", "D1"):
    for m in Cc.model.unique():
        x = Cc[(Cc.model == m) & (Cc.construction == kind)].set_index("cond")
        f_ = lambda c: " / ".join(f"{100 * x.loc[c, k]:.0f}" for k in ("set", "q0", "q1", "other", "non_digit"))  # noqa: E731
        md.append(f"| {kind} | {SHORT[m]} | " + " | ".join(f_(c) for c in ("none", "v_dist3", "v_progression@L*", "v_constant@L*", "v_copy@L*", "random_dir", "v_perm3")) + " |")
md += ["", "## D3 按“末格查表先出现的那一行给的值”拆开（v_dist3 下补集合答案的比例）", "", "| 模型 | 先出现的行给 z：n，不注入 → v_dist3 | 先出现的行给 x：n，不注入 → v_dist3 | 差 [95%]（两组独立 bootstrap） |", "|---|---|---|---|"]
for r in Sp.itertuples():
    md.append(f"| {SHORT[r.model]} | {r.n_z_first}，{pct(r.none_z_first)} → {pct(r.set_z_first)} | {r.n_x_first}，{pct(r.none_x_first)} → {pct(r.set_x_first)} | {ci(r.diff, r.lo, r.hi)} |")
md.append("")

# ---------- R9b (post hoc) ----------
md += ["## R9b（事后）：R4 的构造 A、C 上 v_dist3 注入后 top-1 落在哪", "", "A、C 上首列读法的预测恒等于正确答案（脚本逐题核对），所以它和 top-1 的吻合率就是准确率。", "",
       "| 构造 | 模型 | n | 首列读法预测 = 答案的题 | v_dist3 下 top-1 = 答案（= 首列读法预测） | 答错的题：查询行首格 / 第二格 / 其他数字 / 非数字（占全部题的 %） | 不注入：答对 / 首格 / 第二格 / 其他 / 非数字 |", "|---|---|---|---|---|---|---|"]
for m in MODELS:
    f = os.path.join(RES, m, "R14_eb_layers", "items.csv.gz")
    if not os.path.exists(f):
        continue
    df = add_metrics(pd.read_csv(f, dtype={"matrix": str}))
    for tgt in ("perm3A", "perm3C"):
        g = df[(df.target == tgt) & df.full_correct.astype(bool)]
        out = {}
        for cond in ("fv:distribute_three", "none"):
            x = g[g.cond == cond]
            mats = x.matrix.str.split("|")
            q0, q1 = mats.str[2].str[0].astype(int).values, mats.str[2].str[1].astype(int).values
            fc = np.array([[int(r[0]) for r in mm[:2] if int(r[0]) not in (a_, b_)] for mm, a_, b_ in zip(mats, q0, q1)], dtype=object)
            fc_pred = np.array([c[0] if len(set(c)) == 1 else -1 for c in fc])
            top, isd, ans = x.pred.values, x.top_is_digit.values.astype(bool), x.answer.values
            out[cond] = {"n": len(x), "fc_eq_ans": float((fc_pred == ans).mean()), "set": float((isd & (top == ans)).mean()), "q0": float((isd & (top == q0)).mean()),
                         "q1": float((isd & (top == q1)).mean()), "other": float((isd & (top != ans) & (top != q0) & (top != q1)).mean()), "nd": float((~isd).mean())}
        a, b = out["fv:distribute_three"], out["none"]
        md.append(f"| {tgt[-1]} | {SHORT[m]} | {a['n']} | {pct(a['fc_eq_ans'])} | {pct(a['set'])} | {100 * a['q0']:.0f} / {100 * a['q1']:.0f} / {100 * a['other']:.0f} / {100 * a['nd']:.0f} | "
                  f"{100 * b['set']:.0f} / {100 * b['q0']:.0f} / {100 * b['q1']:.0f} / {100 * b['other']:.0f} / {100 * b['nd']:.0f} |")
open(os.path.join(RES, "R9_summary.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
