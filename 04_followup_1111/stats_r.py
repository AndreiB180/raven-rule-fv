"""Statistics for the 11/12 follow-up runs R1-R6, R8 (CPU; numpy / pandas / scipy).  python stats_r.py -> results/R_summary.md, R_*.csv
Definitions as in the pre-registration (preregistration/R1-R8_prereg_02325b4.md): items solved in full context; accuracy =
answer strictly first among the ten digits and top-1 token is a digit; paired differences with a 95% bootstrap interval
over items (2000 draws) and an exact sign test."""
import json
import os

import numpy as np
import pandas as pd

from stats_common import HERE, LP, MODELS, RES, SHORT, add_metrics, boot_mean, ci, fp, pct, sign_p, wilson

md = ["# 11/12 补跑 R1–R8 的统计（`stats_r.py` 生成）", ""]
OTH = ["constant", "progression", "copy"]


def have(sub, f="items.csv.gz"):
    return [m for m in MODELS if os.path.exists(os.path.join(RES, m, sub, f))]


# ---------------- R1 / R4 ----------------
r1, r4, sweep_rows = [], [], []
for m in have("R14_eb_layers"):
    df = add_metrics(pd.read_csv(os.path.join(RES, m, "R14_eb_layers", "items.csv.gz"), dtype={"matrix": str}))
    meta = json.load(open(os.path.join(RES, m, "R14_eb_layers", "meta.json")))
    for tgt, g in df.groupby("target", sort=False):
        full_acc = g[g.cond == "clean_full"].full_correct.mean()
        g = g[g.full_correct.astype(bool) & (g.cond != "clean_full")]
        C = g.pivot(index="item", columns="cond", values="correct").astype(float)
        own = "distribute_three" if tgt == "distribute_three" else "perm3"
        rnd = C[[c for c in C.columns if c.startswith("random")]].mean(axis=1)
        for off in range(-4, 3):
            cols = {k: f"lay{off:+d}:{k}" for k in ["missing", "perm3", "distribute_three"] + OTH}
            if cols["missing"] not in C:
                continue
            best = max(OTH, key=lambda k: C[cols[k]].mean())
            for v in ("missing", "distribute_three", "perm3"):
                d = C[cols[v]] - C[cols[best]]
                a = boot_mean(d.values, m, tgt, off, v)
                sweep_rows.append({"model": m, "target": tgt, "offset": off, "layer": meta["centre"][tgt] + off, "vector": v, "n": len(C), "none": C["none"].mean(),
                                   "acc": C[cols[v]].mean(), "best_other": best, "best": C[cols[best]].mean(), "d": a[0], "lo": a[1], "hi": a[2], "p": sign_p(d.values),
                                   "own_at_layer": C[cols[own]].mean(), "random_at_centre": rnd.mean()})
        # R4: own-layer comparison of v_dist3 on the perm3 constructions (and of every transferred vector, for reference)
        best = max(OTH, key=lambda k: C[f"fv:{k}"].mean())
        for v in ("distribute_three", "missing", "perm3"):
            d = C[f"fv:{v}"] - C[f"fv:{best}"]
            a = boot_mean(d.values, m, tgt, "own", v)
            d2 = C[f"fv:{v}"] - rnd
            a2 = boot_mean(d2.values, m, tgt, "ownr", v)
            r4.append({"model": m, "target": tgt, "vector": v, "n": len(C), "full_acc": full_acc, "none": C["none"].mean(), "acc": C[f"fv:{v}"].mean(),
                       "best_other": best, "best": C[f"fv:{best}"].mean(), "random": rnd.mean(), "d": a[0], "lo": a[1], "hi": a[2], "p": sign_p(d.values),
                       "d_rand": a2[0], "lo_rand": a2[1], "hi_rand": a2[2], "own_vec": C[f"fv:{own}"].mean()})
S = pd.DataFrame(sweep_rows)
R4 = pd.DataFrame(r4)
if len(S):
    S.to_csv(os.path.join(RES, "R1_layer_sweep.csv"), index=False)
    R4.to_csv(os.path.join(RES, "R4_perm3_constructions.csv"), index=False)
    md += ["## R1：v_missing 注在 dist3 的层（打乱的 dist3 题，α=1，新种子）", "",
           "| 模型 | n | L* | 不注入 | v_dist3@L* | v_missing@L* | 同层其他规则最高 | 差 [95%] | p | 占 v_dist3 恢复量 | 7 层里 v_missing 显著高于同层其他最高的层数 | v_missing 最佳层（准确率） |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in S.model.unique():
        x = S[(S.model == m) & (S.target == "distribute_three") & (S.vector == "missing")]
        r = x[x.offset == 0].iloc[0]
        frac = (r.acc - r.none) / (r.own_at_layer - r.none)
        nsig = int(((x.lo > 0) & (x.p < 0.05)).sum())
        b = x.sort_values("acc", ascending=False).iloc[0]
        md.append(f"| {SHORT[m]} | {r.n} | {r.layer} | {pct(r.none)} | {pct(r.own_at_layer)} | {pct(r.acc)} | {pct(r.best)}（{r.best_other}） | {ci(r.d, r.lo, r.hi)} | {fp(r.p)} | "
                  f"{100 * frac:.0f}% | {nsig} / {len(x)} | 第 {b.layer} 层（{pct(b.acc)}） |")
    md += ["", "逐层（v_missing 准确率 / 同层其他规则最高 / v_dist3 在该层；偏移相对 L*）：", "", "| 模型 | " + " | ".join(f"{o:+d}" for o in range(-4, 3)) + " |", "|---|" + "---|" * 7]
    for m in S.model.unique():
        x = S[(S.model == m) & (S.target == "distribute_three")]
        cells = []
        for o in range(-4, 3):
            a = x[(x.offset == o) & (x.vector == "missing")]
            b = x[(x.offset == o) & (x.vector == "distribute_three")]
            cells.append("–" if a.empty else f"{100 * a.acc.iloc[0]:.0f} / {100 * a.best.iloc[0]:.0f} / {100 * b.acc.iloc[0]:.0f}")
        md.append(f"| {SHORT[m]} | " + " | ".join(cells) + " |")
    md += ["", "perm3 目标（两种构造混合，层以 v_perm3 的层为中心）上 v_missing 在中心层：" +
           "；".join(f"{SHORT[m]} {pct(r.acc)} 对同层其他最高 {pct(r.best)}，差 {ci(r.d, r.lo, r.hi)}，p {fp(r.p)}"
                     for m in S.model.unique() for r in [S[(S.model == m) & (S.target == "perm3") & (S.vector == "missing") & (S.offset == 0)].iloc[0]]) + "。", ""]
    md += ["## R4：查表无定义的 perm3 构造（打乱，α=1，各向量注在自己的层）", "",
           "| 构造 | 模型 | n（完整上下文准确率） | 不注入 | v_dist3 | 其他规则最高 | 随机头 | v_dist3 − 其他规则最高 [95%] | p | v_dist3 − 随机头 | v_perm3（参照） | v_missing |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for tgt in ("perm3A", "perm3C", "perm3"):
        for m in R4.model.unique():
            x = R4[(R4.model == m) & (R4.target == tgt)].set_index("vector")
            r = x.loc["distribute_three"]
            md.append(f"| {tgt} | {SHORT[m]} | {r.n}（{pct(r.full_acc)}） | {pct(r.none)} | {pct(r.acc)} | {pct(r.best)}（{r.best_other}） | {pct(r.random)} | {ci(r.d, r.lo, r.hi)} | {fp(r.p)} | "
                      f"{ci(r.d_rand, r.lo_rand, r.hi_rand)} | {pct(x.loc['perm3'].acc)} | {pct(x.loc['missing'].acc)} |")
    md.append("")

# ---------------- R2 ----------------
rows = []
for m in have("R2_ablate_variants"):
    df = add_metrics(pd.read_csv(os.path.join(RES, m, "R2_ablate_variants", "items.csv.gz"), dtype={"matrix": str}))
    for task, g in df.groupby("task", sort=False):
        C = g.pivot(index="item", columns="cond", values="correct").astype(float)
        M = g.pivot(index="item", columns="cond", values="margin")
        keep = C.index[C["clean"] == 1]
        C, M = C.loc[keep], M.loc[keep]
        gap = (M["clean"] - M["corrupted_prompt"]).mean()
        for c in C.columns:
            if c in ("clean", "corrupted_prompt") or "|fv|" not in c:
                continue
            s, _, v = c.split("|fv|")[0], None, c.split("|fv|")[1]
            rc = [x for x in C.columns if x.startswith(s + "|rand") and x.endswith("|" + v)]
            drop = (M["clean"] - M[c])
            rows.append({"model": m, "task": task, "heads": s.split("|")[0], "k": int(s.split("|k")[1]), "variant": v, "n": len(C), "acc": C[c].mean(),
                         "acc_rand": C[rc].mean(axis=1).mean(), "acc_rand_min": C[rc].mean().min(), "drop": drop.mean(), "drop_rand": (M["clean"].values[:, None] - M[rc].values).mean(),
                         "gap": gap, "frac": drop.mean() / gap, "frac_rand": (M["clean"].values[:, None] - M[rc].values).mean() / gap,
                         "margin_clean": M["clean"].mean(), "margin_cor": M["corrupted_prompt"].mean()})
R2 = pd.DataFrame(rows)
if len(R2):
    R2.to_csv(os.path.join(RES, "R2_variants.csv"), index=False)
    VS = ["mean_last", "zero_last", "rcor0_last", "rcor1_last", "rfull0_last", "rfull1_last", "mean_all", "zero_all", "rcor0_all", "rcor1_all"]
    md += ["## R2：换消融方式、换位置（自己的头；格子 = 准确率 / margin 下降占“完整 − 打乱”差距的比例；括号 = 同层随机头的同两项）", "",
           "rcor = 另一道同任务题打乱提示上的实际输出（两个供体分别列）；rfull = 另一道同任务题完整提示上的实际输出；_last 只换最后一个 token，_all 换所有位置。", ""]
    for task in ("distribute_three", "constant", "copy", "prog:-1", "prog:+1"):
        for k in sorted(R2.k.unique()):
            hd = task if not task.startswith("prog") else "progression"
            x = R2[(R2.task == task) & (R2.heads == hd) & (R2.k == k)]
            if x.empty:
                continue
            md += [f"**{task} 题，{hd} 的前 {k} 个头**", "", "| 模型 | " + " | ".join(VS) + " |", "|---|" + "---|" * len(VS)]
            for m in x.model.unique():
                y = x[x.model == m].set_index("variant")
                md.append(f"| {SHORT[m]} | " + " | ".join(f"{100 * y.loc[v, 'acc']:.0f}% / {100 * y.loc[v, 'frac']:.0f}%（{100 * y.loc[v, 'acc_rand']:.0f}% / {100 * y.loc[v, 'frac_rand']:.0f}%）"
                                                          if v in y.index else "–" for v in VS) + " |")
            md.append("")

# ---------------- R5 ----------------
rows = []
for m in have("R5_transplant_ablate"):
    df = pd.read_csv(os.path.join(RES, m, "R5_transplant_ablate", "items.csv.gz"))
    df["d3"], df["pr"] = (df.follow == "dist3").astype(float), (df.follow == "prog").astype(float)
    for ctx, g in df.groupby("context"):
        D3 = g.pivot(index="item", columns="cond", values="d3")
        PR = g.pivot(index="item", columns="cond", values="pr")
        for v in ("mean", "zero", "rcor0"):
            rc = [c for c in D3.columns if c.startswith("rand") and c.endswith("|" + v)]
            d = D3[f"fv|{v}"] - D3[rc].mean(axis=1)
            a = boot_mean(d.values, m, ctx, v)
            e = PR[f"fv|{v}"] - PR[rc].mean(axis=1)
            b = boot_mean(e.values, m, ctx, v, "pr")
            rows.append({"model": m, "context": ctx, "variant": v, "n": len(D3), "none_d3": D3["none"].mean(), "none_pr": PR["none"].mean(), "fv_d3": D3[f"fv|{v}"].mean(),
                         "fv_pr": PR[f"fv|{v}"].mean(), "rand_d3": D3[rc].mean(axis=1).mean(), "rand_pr": PR[rc].mean(axis=1).mean(), "d": a[0], "lo": a[1], "hi": a[2],
                         "p": sign_p(d.values), "d_pr": b[0], "lo_pr": b[1], "hi_pr": b[2], "rcor1_d3": D3["fv|rcor1"].mean() if v == "rcor0" else np.nan,
                         "n_heads": f"{g.n_heads.min()}–{g.n_heads.max()}"})
R5 = pd.DataFrame(rows)
if len(R5):
    R5.to_csv(os.path.join(RES, "R5_transplant_ablate.csv"), index=False)
    md += ["## R5：移植用的那组头（prog,d ∪ dist3 的前 10 个头）在 100 道歧义题上的消融（最后一个 token）", "",
           "格子：答 dist3 / 答 progression 的比例。差 = 规则头 − 同层随机头 5 组平均（答 dist3 的比例，逐题配对）。", "",
           "| 上下文 | 模型（头数） | 不干预 | mean：规则头 | mean：随机头 | 差 [95%]，p | zero：规则头 | 差 | rcor：规则头（两个供体） | 差 | 答 progression 的变化（mean，规则头 − 随机头） |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ctx in ("full_K2", "full_K0", "corrupted"):
        for m in R5.model.unique():
            x = R5[(R5.model == m) & (R5.context == ctx)].set_index("variant")
            a, z, r = x.loc["mean"], x.loc["zero"], x.loc["rcor0"]
            md.append(f"| {ctx} | {SHORT[m]}（{a.n_heads}） | {pct(a.none_d3)} / {pct(a.none_pr)} | {pct(a.fv_d3)} / {pct(a.fv_pr)} | {pct(a.rand_d3)} / {pct(a.rand_pr)} | {ci(a.d, a.lo, a.hi)}，p {fp(a.p)} | "
                      f"{pct(z.fv_d3)} / {pct(z.fv_pr)} | {ci(z.d, z.lo, z.hi)} | {pct(r.fv_d3)}、{pct(r.rcor1_d3)} / {pct(r.fv_pr)} | {ci(r.d, r.lo, r.hi)} | {ci(a.d_pr, a.lo_pr, a.hi_pr)} |")
    md.append("")

# ---------------- R3 ----------------
ra, rf, rules = [], [], []
for m in have("R3_overshoot", "items_a.csv.gz"):
    meta = json.load(open(os.path.join(RES, m, "R3_overshoot", "meta.json")))
    for n, e in meta["rules"].items():
        if e["L"] is not None or e["N"] is not None:
            rules.append(f"{SHORT[m]} {n}：层 {e['layer']}（另三个的中位数 {e['median_layer_others']:g}）" + (f" → 第 {e['L']} 层（valid {e['orig_valid_acc']:.3f} → {e['L_valid_acc']:.3f}）" if e["L"] is not None else "") +
                         f"；范数 {e['norm']:.1f}（另三个的中位数 {e['median_norm_others']:.1f}）" + (f" → 乘 {e['N']:.2f}" if e["N"] is not None else ""))
    df = pd.read_csv(os.path.join(RES, m, "R3_overshoot", "items_a.csv.gz"))
    df["pr"] = (df.follow == "prog").astype(float)
    for (ctx, var, a), g in df[df.alpha > 0].groupby(["context", "variant", "alpha"]):
        P = g.pivot(index="item", columns="intervention", values="pr")
        oc = [c for c in P.columns if c.startswith("add_plus_o")]
        any_ = P[oc].max(axis=1)
        dd = g[g.intervention == "add_plus"].set_index("item").d
        e = {"model": m, "context": ctx, "variant": var, "alpha": a, "n": len(P), "add_plus": P["add_plus"].mean(), "rand_plus": P["rand_plus"].mean(), "other_mean": P[oc].mean(axis=1).mean(),
             "other_any": any_.mean(), "add_prog": P["add_prog"].mean(), "p_vs_rand": sign_p((P["add_plus"] - P["rand_plus"]).values), "p_vs_any": sign_p((P["add_plus"] - any_).values),
             "none": df[(df.context == ctx) & (df.intervention == "none")].pr.mean()}
        for d in (-2, -1, 1, 2):
            e[f"plus_d{d:+d}"] = P["add_plus"][dd == d].mean()
            e[f"prog_d{d:+d}"] = P["add_prog"][dd == d].mean()
            e[f"n_d{d:+d}"] = int((dd == d).sum())
        ra.append(e)
    f = os.path.join(RES, m, "R3_overshoot", "items_f2.csv.gz")
    if os.path.exists(f):
        d2 = add_metrics(pd.read_csv(f, dtype={"matrix": str}))
        d2 = d2[d2.full_correct.astype(bool)]
        d2["digit_first"] = d2.margin > 0
        for a in (1.0, 3.0):
            for var in ("orig", "L", "N", "LN"):
                own, pool, none_, same, diff, own_dig, pool_dig = [], [], [], [], [], [], []
                nd = {}
                for d in ("-2", "-1", "+1", "+2"):
                    g = d2[(d2.target == f"prog:{d}")]
                    key_ = g.cond + "|" + g.variant + "|" + g.alpha.astype(str)
                    C = g.assign(k=key_).pivot(index="item", columns="k", values="correct").astype(float)
                    Dg = g.assign(k=key_).pivot(index="item", columns="k", values="digit_first").astype(float)
                    nd[d] = len(C)
                    if len(C):
                        own.append(C[f"prog:{d}|{var}|{a}"]), pool.append(C[f"prog:pooled|orig|{a}"]), none_.append(C["none|orig|0.0"])
                        own_dig.append(Dg[f"prog:{d}|{var}|{a}"]), pool_dig.append(Dg[f"prog:pooled|orig|{a}"])
                    g = d2[(d2.target == f"plus:{d}")]
                    key_ = g.cond + "|" + g.variant + "|" + g.alpha.astype(str)
                    C = g.assign(k=key_).pivot(index="item", columns="k", values="correct").astype(float)
                    if len(C):
                        same.append(C[f"prog:{d}|{var}|{a}"]), diff.append(C[[f"prog:{j}|{var}|{a}" for j in ("-2", "-1", "+1", "+2") if j != d]].mean(axis=1))
                own, pool, none_, same, diff, own_dig, pool_dig = (pd.concat(x) for x in (own, pool, none_, same, diff, own_dig, pool_dig))
                a1, a2, a3 = boot_mean((own - pool).values, m, var, a, "op"), boot_mean((same - diff).values, m, var, a, "sd"), boot_mean((own_dig - pool_dig).values, m, var, a, "dg")
                rf.append({"model": m, "variant": var, "alpha": a, "n_prog": len(own), "n_by_d": "/".join(str(nd[d]) for d in ("-2", "-1", "+1", "+2")), "none": none_.mean(), "own": own.mean(),
                           "pooled": pool.mean(), "d": a1[0], "lo": a1[1], "hi": a1[2], "p": sign_p((own - pool).values), "n_plus": len(same), "same": same.mean(), "diff": diff.mean(),
                           "d2": a2[0], "lo2": a2[1], "hi2": a2[2], "p2": sign_p((same - diff).values), "d_dig": a3[0], "lo_dig": a3[1], "hi_dig": a3[2]})
RA, RF = pd.DataFrame(ra), pd.DataFrame(rf)
if len(RA):
    RA.to_csv(os.path.join(RES, "R3_ambiguous.csv"), index=False)
    md += ["## R3：过冲的向量按事先写死的规则换层 / 归一范数", "", "规则点到的向量：" + ("；".join(rules) if rules else "没有") + "。", "",
           "**(a) 歧义题，打乱上下文，α=3，答 a+3d 的比例**（p：v_plus,k=d 对同范数随机方向 / 对“任一错步长”的精确 McNemar）", "",
           "| 模型 | 版本 | v_plus,k=d | 随机方向 | 错步长平均 / 任一 | p（随机 / 任一） | v_prog,d | v_plus 按 d：−2 / −1 / +1 / +2（题数） | v_prog 按 d |", "|---|---|---|---|---|---|---|---|---|"]
    for m in RA.model.unique():
        for var in ("orig", "L", "N", "LN"):
            x = RA[(RA.model == m) & (RA.context == "corrupted") & (RA.alpha == 3) & (RA.variant == var)]
            if x.empty:
                continue
            r = x.iloc[0]
            if var != "orig" and not any(SHORT[m] + " " in s for s in rules):
                continue
            md.append(f"| {SHORT[m]} | {var} | {pct(r.add_plus)} | {pct(r.rand_plus)} | {pct(r.other_mean)} / {pct(r.other_any)} | {fp(r.p_vs_rand)} / {fp(r.p_vs_any)} | {pct(r.add_prog)} | " +
                      " / ".join(pct(r[f'plus_d{d:+d}']) for d in (-2, -1, 1, 2)) + "（" + " / ".join(str(r[f'n_d{d:+d}']) for d in (-2, -1, 1, 2)) + "） | " +
                      " / ".join(pct(r[f'prog_d{d:+d}']) for d in (-2, -1, 1, 2)) + " |")
    md += ["", "α 网格（打乱上下文，v_plus,k=d / v_prog,d 答 a+3d，%）：", "", "| 模型 | 版本 | α=1 | α=2 | α=3 | α=4 |", "|---|---|---|---|---|---|"]
    for m in RA.model.unique():
        for var in ("orig", "LN"):
            if var != "orig" and not any(SHORT[m] + " " in s for s in rules):
                continue
            x = RA[(RA.model == m) & (RA.context == "corrupted") & (RA.variant == var)].set_index("alpha")
            md.append(f"| {SHORT[m]} | {var} | " + " | ".join(f"{100 * x.loc[a, 'add_plus']:.0f} / {100 * x.loc[a, 'add_prog']:.0f}" for a in (1.0, 2.0, 3.0, 4.0)) + " |")
    md.append("")
if len(RF):
    RF.to_csv(os.path.join(RES, "R3_f2.csv"), index=False)
    md += ["**(b) 留出 F2 重测（新种子 1100）**", "",
           "| 模型 | 版本 | α | n（d = −2/−1/+1/+2） | 不注入 | 同 d 的 v_prog | 混合 d | 差 [95%]，p | 只在数字里比的差 | n（+k） | k 相同 | k 不同 | 差 [95%]，p |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in RF.itertuples():
        md.append(f"| {SHORT[r.model]} | {r.variant} | {r.alpha:g} | {r.n_prog}（{r.n_by_d}） | {pct(r.none)} | {pct(r.own)} | {pct(r.pooled)} | {ci(r.d, r.lo, r.hi)}，p {fp(r.p)} | {ci(r.d_dig, r.lo_dig, r.hi_dig)} | "
                  f"{r.n_plus} | {pct(r.same)} | {pct(r.diff)} | {ci(r.d2, r.lo2, r.hi2)}，p {fp(r.p2)} |")
    md.append("")

# ---------------- R6 ----------------
r6 = []
for m in have("R3_overshoot", "items_pm2.csv.gz"):
    df = pd.read_csv(os.path.join(RES, m, "R3_overshoot", "items_pm2.csv.gz"), dtype={"matrix": str})
    df["pr"] = (df.follow == "prog").astype(float)
    g = df.groupby(["d", "intervention", "offset", "alpha"]).agg(rate=("pr", "mean"), n=("pr", "size"), n_mat=("matrix", "nunique"), dig=("top_is_digit", "mean")).reset_index()
    g["model"] = m
    r6.append(g)
if r6:
    R6 = pd.concat(r6)
    R6.to_csv(os.path.join(RES, "R6_pm2_scan.csv"), index=False)
    md += ["## R6（探索）：d=±2 的 +k 向量，层 × 强度扫描（打乱的歧义题，每个 d 60 题、6 种矩阵）", "",
           "| 模型 | d | 不干预 | v_prog,d 原层：α=1/2/3/4/6 | v_plus,d 原层：α=1/2/3/4/6 | v_plus 最好的（偏移，α）及同设置随机方向 | 范数缩到 |v_prog| 后最好的（偏移，α）及随机方向 | ≥ 70% 且随机 ≤ 20% 的组合数（原范数 / 缩放） |", "|---|---|---|---|---|---|---|---|"]
    for m in R6.model.unique():
        for d in (-2, 2):
            x = R6[(R6.model == m) & (R6.d == d)]
            none = x[x.intervention == "none"].rate.iloc[0]
            pg = x[x.intervention == "add_prog"].sort_values("alpha").rate
            p0 = x[(x.intervention == "add_plus") & (x.offset == 0)].sort_values("alpha").rate
            rr = x[x.intervention == "rand_plus"].set_index(["offset", "alpha"]).rate
            out = []
            cnt = []
            for iv in ("add_plus", "add_plus_normprog"):
                y = x[x.intervention == iv].sort_values("rate", ascending=False)
                b = y.iloc[0]
                out.append(f"{pct(b.rate)}（{int(b.offset):+d}，α={b.alpha:g}）；随机 {pct(rr.loc[(b.offset, b.alpha)])}")
                cnt.append(int(sum((r_.rate >= 0.7) and (rr.loc[(r_.offset, r_.alpha)] <= 0.2) for r_ in y.itertuples())))
            md.append(f"| {SHORT[m]} | {d:+d} | {pct(none)} | " + " / ".join(f"{100 * v:.0f}" for v in pg) + " | " + " / ".join(f"{100 * v:.0f}" for v in p0) + f" | {out[0]} | {out[1]} | {cnt[0]} / {cnt[1]}（共 45） |")
    md.append("")

# ---------------- R8 ----------------
f_new = os.path.join(RES, "Qwen2.5-3B", "R8_named_main", "items.csv.gz")
f_old = os.path.join(HERE, "..", "03_rpm_attr_fv", "results", "Qwen2.5-3B", "main", "items.csv.gz")
if os.path.exists(f_new) and os.path.exists(f_old):
    a, b = pd.read_csv(f_old, dtype={"tmat": str}), pd.read_csv(f_new, dtype={"tmat": str})
    keys = ["target", "split", "item", "cond", "alpha"]
    mg = a.merge(b, on=keys, suffixes=("_ref", "_new"))
    L17 = [f"lp{j}" for j in range(17)]
    x, y = mg[[c + "_ref" for c in L17]].to_numpy(), mg[[c + "_new" for c in L17]].to_numpy()
    bit = (x == y).all(axis=1)
    md += ["## R8：按 03 主实验的原命令在 server B 上重跑 3B 的 10 个任务", "",
           f"03（srvA）{len(a)} 行，重跑 {len(b)} 行，对上 {len(mg)} 行；17 个候选的 log 概率逐位相同的行占 {100 * bit.mean():.2f}%，最大差 {np.abs(x - y).max():.3g}；"
           f"top-1 相同 {100 * (mg.top_ref == mg.top_new).mean():.2f}%，correct 相同 {100 * (mg.correct_ref == mg.correct_new).mean():.2f}%。", ""]
    json.dump({"rows_ref": len(a), "rows_new": len(b), "matched": len(mg), "bitwise_rows": float(bit.mean()), "max_abs_diff": float(np.abs(x - y).max()),
               "top_equal": float((mg.top_ref == mg.top_new).mean())}, open(os.path.join(RES, "R8_compare.json"), "w"), indent=1)
open(os.path.join(RES, "R_summary.md"), "w").write("\n".join(md))
print("\n".join(md)[:6000])
