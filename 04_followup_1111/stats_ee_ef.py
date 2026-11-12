"""E-E / E-F statistics (CPU): first-stage results of the new models (Qwen2.5-0.5B, 1.5B, Mistral-7B-v0.3), with the
definitions of 02_rpm_rule_fv/stats_analysis.py section F (held-out items solved in full context, paired per item,
bootstrap 2000, exact sign test / Wilcoxon, Holm within a model over the same family of tests).
python stats_ee_ef.py  -> results/EE_EF_summary.{md,json}"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from stats_common import LP, RES, SHORT, boot_mean, ci, fp, pct, sign_p, wilson

NEW = ["Qwen2.5-0.5B", "Qwen2.5-1.5B", "Mistral-7B-v0.3"]
DS_ = ["-2", "-1", "+1", "+2"]


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def load(m):
    f = os.path.join(RES, m, "stats_eval", "items.csv.gz")
    if not os.path.exists(f):
        return None
    df = pd.read_csv(f, dtype={"matrix": str})
    lp, ans = df[LP].to_numpy(), df.answer.to_numpy().astype(int)
    i = np.arange(len(df))
    oth = lp.copy()
    oth[i, ans] = -np.inf
    df["margin"] = lp[i, ans] - oth.max(axis=1)
    df["correct"] = df.top_is_digit.astype(bool) & (lp.argmax(1) == ans)
    return df


def table(df, task, target, alpha):
    d = df[(df.task == task) & (df.target == target) & (df.alpha == alpha) & df.full_correct.astype(bool)]
    return d.pivot(index="item", columns="cond", values="correct").astype(float), d.pivot(index="item", columns="cond", values="margin")


def pa(a, b, *seed):
    d = np.asarray(a, float) - np.asarray(b, float)
    return (*boot_mean(d, *seed), sign_p(d))


def pm(a, b, *seed):
    d = np.asarray(a, float) - np.asarray(b, float)
    return (*boot_mean(d, *seed), stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0)


J, md = {}, ["# E-E / E-F：新模型的第一阶段结果（`stats_ee_ef.py` 生成）", ""]
for m in NEW:
    base = os.path.join(RES, m)
    if not os.path.isdir(base):
        continue
    md += [f"## {SHORT[m]}", ""]
    J[m] = {}
    f = os.path.join(base, "behavior", "behavior.csv")
    if os.path.exists(f):
        b = pd.read_csv(f)
        b = b[b.rule.isin(["constant", "progression", "distribute_three", "arithmetic", "copy"])]
        pv = b.pivot_table(index="rule", columns=["condition", "K"], values="acc")
        md += ["**行为（`behavior.py`，每条规则 200 题）**", "", "| 规则 | 零示例（只有查询行） | 完整 K=0 / 1 / 2 / 4 | 打乱 K=0 / 1 / 2 / 4 |", "|---|---|---|---|"]
        for r in ["constant", "progression", "distribute_three", "arithmetic", "copy"]:
            md.append(f"| {r} | {pct(pv.loc[r, ('zero', 0)])} | " + " / ".join(pct(pv.loc[r, ('full', k)]) for k in (0, 1, 2, 4)) + " | " +
                      " / ".join(pct(pv.loc[r, ('corrupted', k)]) for k in (0, 1, 2, 4)) + " |")
        md.append("")
        J[m]["behavior"] = {f"{r}|{c}|K{k}": float(pv.loc[r, (c, k)]) for r in pv.index for c, k in pv.columns if pv.loc[r, (c, k)] == pv.loc[r, (c, k)]}
    f = os.path.join(base, "v1_K2", "summary.json")
    if os.path.exists(f):
        s = json.load(open(f))
        bh = pd.read_csv(os.path.join(base, "v1_K2", "behavior.csv")).set_index("rule")
        md += ["**v1 提取（`rule_fv.py`，原测试集 200 题，完整 / 打乱 / 零示例；注入层 / 层数）**", ""]
        nl = None
        for r in ["constant", "progression", "distribute_three", "arithmetic", "copy"]:
            if r in bh.index:
                md.append(f"- {r}：{pct(bh.loc[r, 'full'])} / {pct(bh.loc[r, 'corrupted'])} / {pct(bh.loc[r, 'zero'])}；" +
                          (f"注入层 {s['best_layer'][r]}，|v| = {s['fv_norm'][r]:.1f}" if r in s["extracted"] else "完整上下文准确率不到 0.3，没提向量"))
        md.append("")
        J[m]["v1"] = {"extracted": s["extracted"], "best_layer": s["best_layer"], "elapsed_s": s.get("elapsed_s")}
    df = load(m)
    if df is not None:
        F1, tests = {}, []
        for r in ("constant", "distribute_three", "progression"):
            C, M = table(df, "v1", r, 1.0)
            if f"fv:{r}" not in C or len(C) == 0:
                continue
            others = [c for c in C.columns if (c.startswith("fv:") and c not in (f"fv:{r}", "fv:copy")) or c == "ctrl:mean_of_rules"]
            best = max(others, key=lambda c: C[c].mean())
            rnd = [c for c in C.columns if c.startswith("random")]
            e = {"n": len(C), "none": C["none"].mean(), "own": C[f"fv:{r}"].mean(), "best_other": best, "best": C[best].mean(), "random": C[rnd].mean(axis=1).mean(),
                 "copy": C["fv:copy"].mean() if "fv:copy" in C else np.nan,
                 "acc_vs_best": pa(C[f"fv:{r}"], C[best], m, r, "ab"), "lgt_vs_best": pm(M[f"fv:{r}"], M[best], m, r, "lb"),
                 "acc_vs_rand": pa(C[f"fv:{r}"], C[rnd].mean(axis=1), m, r, "ar"), "lgt_vs_rand": pm(M[f"fv:{r}"], M[rnd].mean(axis=1), m, r, "lr")}
            F1[r] = e
            tests += [(r, t) for t in ("acc_vs_best", "lgt_vs_best", "acc_vs_rand", "lgt_vs_rand")]
        own, pool, none_, mo, mp, nd = [], [], [], [], [], {}
        for d in DS_:
            C, M = table(df, "v2", f"prog:{d}", 3.0)
            nd[d] = len(C)
            if len(C):
                own.append(C[f"prog:{d}"]), pool.append(C["prog:pooled"]), none_.append(C["none"]), mo.append(M[f"prog:{d}"]), mp.append(M["prog:pooled"])
        F2 = None
        if own:
            own, pool, none_, mo, mp = (pd.concat(x) for x in (own, pool, none_, mo, mp))
            same, diff, ms, mdf, nk = [], [], [], [], {}
            for k in DS_:
                C, M = table(df, "v2", f"plus:{k}", 3.0)
                nk[k] = len(C)
                if len(C):
                    o = [f"prog:{j}" for j in DS_ if j != k]
                    same.append(C[f"prog:{k}"]), diff.append(C[o].mean(axis=1)), ms.append(M[f"prog:{k}"]), mdf.append(M[o].mean(axis=1))
            same, diff, ms, mdf = (pd.concat(x) for x in (same, diff, ms, mdf))
            F2 = {"n_prog_by_d": nd, "n_plus_by_k": nk, "none": none_.mean(), "own": own.mean(), "pooled": pool.mean(),
                  "acc_own_vs_pooled": pa(own, pool, m, "op"), "lgt_own_vs_pooled": pm(mo, mp, m, "lop"), "same": same.mean(), "diff": diff.mean(),
                  "acc_same_vs_diff": pa(same, diff, m, "sd"), "lgt_same_vs_diff": pm(ms, mdf, m, "lsd")}
            tests += [("v2", t) for t in ("acc_own_vs_pooled", "lgt_own_vs_pooled", "acc_same_vs_diff", "lgt_same_vs_diff")]
        hp = holm([(F2 if r == "v2" else F1[r])[t][3] for r, t in tests]) if tests else []
        H = {(r, t): q for (r, t), q in zip(tests, hp)}
        md += ["**留出 F1（打乱上下文，k=10，α=1；只算完整上下文答对的留出题；p 是模型内 Holm 校正后的）**", "",
               "| 规则 | n | 不注入 | 自己的向量 | 其他最高（是哪个） | 随机头 | copy 向量 | 自己 − 其他最高（百分点） | p | logit 差 | p |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r, e in F1.items():
            md.append(f"| {r} | {e['n']} | {pct(e['none'])} | {pct(e['own'])} | {pct(e['best'])}（{e['best_other'].split(':')[1]}） | {pct(e['random'])} | {pct(e['copy'])} | "
                      f"{ci(*e['acc_vs_best'][:3])} | {fp(H[(r, 'acc_vs_best')])} | {ci(*e['lgt_vs_best'][:3], 1, 2)} | {fp(H[(r, 'lgt_vs_best')])} |")
        md.append("")
        if F2:
            md += ["**留出 F2（α=3）**", "",
                   f"- 按 d 的 v_prog 对混合 d 的 v_prog：n = {sum(nd.values())}（d = −2 / −1 / +1 / +2：{' / '.join(str(nd[d]) for d in DS_)}），不注入 {pct(F2['none'])}，"
                   f"同 d {pct(F2['own'])}，混合 d {pct(F2['pooled'])}；差 {ci(*F2['acc_own_vs_pooled'][:3])}，p {fp(H[('v2', 'acc_own_vs_pooled')])}；"
                   f"logit 差 {ci(*F2['lgt_own_vs_pooled'][:3], 1, 2)}，p {fp(H[('v2', 'lgt_own_vs_pooled')])}。",
                   f"- v_prog,d → +k 任务：n = {sum(nk.values())}，k 相同 {pct(F2['same'])}，k 不同 {pct(F2['diff'])}；差 {ci(*F2['acc_same_vs_diff'][:3])}，"
                   f"p {fp(H[('v2', 'acc_same_vs_diff')])}；logit 差 {ci(*F2['lgt_same_vs_diff'][:3], 1, 2)}，p {fp(H[('v2', 'lgt_same_vs_diff')])}。", ""]
        J[m]["F1"] = {r: {k: (list(map(float, v)) if isinstance(v, tuple) else (v if isinstance(v, str) else float(v))) for k, v in e.items()} for r, e in F1.items()}
        if F2:
            J[m]["F2"] = {k: (list(map(float, v)) if isinstance(v, tuple) else (v if isinstance(v, dict) else float(v))) for k, v in F2.items()}
        J[m]["holm"] = {f"{r}|{t}": float(q) for (r, t), q in H.items()}
    f = os.path.join(base, "v2_transplant", "transplant_items.csv")
    if os.path.exists(f):
        t = pd.read_csv(f)
        t["prog"], t["d3"] = (t.follow == "prog").astype(int), (t.follow == "dist3").astype(int)

        def rate(ctx, iv, a, col="prog"):
            x = t[(t.context == ctx) & (t.intervention == iv) & (t.alpha == a)].set_index("item")[col]
            return x

        def w(x):
            lo, hi = wilson(int(x.sum()), len(x))
            return f"{pct(x.mean())} [{100 * lo:.0f}, {100 * hi:.0f}]"

        md += ["**规则移植（Webb 图 2d，100 题；精确 McNemar，未校正）**", ""]
        a, b = rate("corrupted", "add_prog", 3.0), rate("corrupted", "random", 3.0)
        md.append(f"- 置灰 +prog α=3 答 prog：{w(a)}；随机方向：{w(b)}，p {fp(sign_p((a - b).values))}")
        a, b = rate("corrupted", "add_dist3", 2.0, "d3"), rate("corrupted", "random", 2.0, "d3")
        md.append(f"- 置灰 +dist3 α=2 答 dist3：{w(a)}；随机方向：{w(b)}，p {fp(sign_p((a - b).values))}")
        a = rate("full_K2", "swap", 2.0)
        for iv, nm in (("swap_const", "同组头换成 constant 均值"), ("swap_rand", "随机头换成 progression 均值")):
            b = rate("full_K2", iv, 2.0)
            md.append(f"- 完整 K=2 头内容替换 α=2：{w(a)}；对照 {nm}：{w(b)}，p {fp(sign_p((a - b).values))}")
        md.append(f"- 完整 K=2 头内容替换 α=0.5：{w(rate('full_K2', 'swap', 0.5))}；不干预答 prog：{w(rate('full_K2', 'none', 0.0))}")
        md.append("")
        J[m]["transplant"] = {"cor_add_prog_a3": float(rate("corrupted", "add_prog", 3.0).mean()), "cor_random_a3": float(rate("corrupted", "random", 3.0).mean()),
                              "cor_add_dist3_a2": float(rate("corrupted", "add_dist3", 2.0, "d3").mean()), "full_swap_a2": float(rate("full_K2", "swap", 2.0).mean()),
                              "full_swap_const_a2": float(rate("full_K2", "swap_const", 2.0).mean()), "full_swap_a05": float(rate("full_K2", "swap", 0.5).mean())}
    f = os.path.join(base, "v2_position_patch", "patch.npz")
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        md += [f"**位置修补**：`v2_position_patch/patch.npz` 的键 {sorted(z.files)}；汇总见该目录的图和 log。", ""]
open(os.path.join(RES, "EE_EF_summary.md"), "w").write("\n".join(md))
json.dump(J, open(os.path.join(RES, "EE_EF_summary.json"), "w"), indent=1, ensure_ascii=False)
print("\n".join(md)[:3000])
