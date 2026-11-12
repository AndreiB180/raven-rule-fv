"""E-D statistics (CPU): geometry of the frozen vectors inside each model.  python stats_ed.py -> results/ED_summary.{md,json}
Reads results/<model>/ED_geometry/vecs.npz (ed_dump.py) and the held-out re-test items (stats_eval.py) for the
cross-injection matrix. cos = cosine in the residual stream; cosU = cosine of the centred direct effects on the ten
digit logits (U @ v, U = final-norm weight * digit unembedding rows)."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from stats_common import HERE, LP, MODELS, RES, SHORT

OLD = os.path.join(HERE, "..", "02_rpm_rule_fv", "results", "srvA_1108")
DSS = ["-2", "-1", "+1", "+2"]
V2 = [f"prog:{d}" for d in DSS] + [f"plus:{d}" for d in DSS]
V1 = ["constant", "progression", "distribute_three", "arithmetic", "copy"]


def cosm(X):
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    return X @ X.T


def items_path(m):
    for f in (os.path.join(RES, m, "stats_eval", "items.csv.gz"), os.path.join(OLD, m, "stats_eval", "items.csv.gz")):
        if os.path.exists(f):
            return f
    return None


def effect_matrix(df, task, vec_names, cond_of, targets, alpha):
    """E[a, b] = accuracy gain of vector a on corrupted items of target b over no injection (items solved in full context)."""
    E = np.full((len(vec_names), len(targets)), np.nan)
    for j, t in enumerate(targets):
        g = df[(df.task == task) & (df.target == t) & df.full_correct.astype(bool) & ((df.alpha == alpha))]
        C = g.pivot_table(index="item", columns="cond", values="correct", aggfunc="first").astype(float)
        if len(C) < 10 or "none" not in C:
            continue
        for i, a in enumerate(vec_names):
            if cond_of(a) in C:
                E[i, j] = C[cond_of(a)].mean() - C["none"].mean()
    return E


def mantel(S, E, n_perm=5000, seed=0):
    """Spearman between S[a, b] and E[a, b] over off-diagonal defined cells; p from permuting the vector labels of S."""
    n = len(S)
    off = ~np.eye(n, dtype=bool) & ~np.isnan(E) & ~np.isnan(S)
    if off.sum() < 6:
        return np.nan, np.nan, int(off.sum())
    r0 = stats.spearmanr(S[off], E[off])[0]
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(n)
        Sp = S[np.ix_(p, p)]
        o = ~np.eye(n, dtype=bool) & ~np.isnan(E) & ~np.isnan(Sp)
        cnt += abs(stats.spearmanr(Sp[o], E[o])[0]) >= abs(r0) - 1e-12
    return float(r0), (cnt + 1) / (n_perm + 1), int(off.sum())


def mat_md(M, rows, cols, lay_r=None, lay_c=None):
    out = ["| | " + " | ".join(c + (f"（L{lay_c[c]}）" if lay_c else "") for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for i, r in enumerate(rows):
        out.append(f"| {r}" + (f"（L{lay_r[r]}）" if lay_r else "") + " | " + " | ".join("–" if M[i, j] != M[i, j] else f"{M[i, j]:+.2f}" for j in range(len(cols))) + " |")
    return out


J, md = {}, ["# E-D：向量几何（`stats_ed.py` 生成）", "",
             "cos = 残差流里的余弦；cosU = 投到十个数字 token 的 unembedding 方向（乘末层归一化权重、减去十个数字上的均值）后的余弦。"
             "括号里的 L 是注入层：只有注入层相同或相差不超过 2 层的向量对才算可比（表里照列全部，判读只用可比的并另列全部）。", ""]
for m in MODELS:
    f = os.path.join(RES, m, "ED_geometry", "vecs.npz")
    if not os.path.exists(f):
        continue
    z = np.load(f, allow_pickle=True)
    names = [str(x) for x in z["names"]]
    V, lay = z["V"].astype(np.float64), dict(zip(names, map(int, z["layer"])))
    C = cosm(V)
    hasU = "U" in z.files
    if hasU:
        Eu = V @ z["U"].astype(np.float64).T
        CU = cosm(Eu - Eu.mean(1, keepdims=True))
    ix = {n: i for i, n in enumerate(names)}
    sub = lambda Mx, rs, cs: np.array([[Mx[ix[r], ix[c]] for c in cs] for r in rs])  # noqa: E731
    near = lambda a, b: abs(lay[a] - lay[b]) <= 2  # noqa: E731
    j = {"layers": lay, "n_layers": int(z["n_layers"]) if "n_layers" in z.files else None}
    md += [f"## {SHORT[m]}" + (f"（{j['n_layers']} 层）" if j["n_layers"] else ""), ""]
    P, K_ = [f"v2:prog:{d}" for d in DSS], [f"v2:plus:{d}" for d in DSS]
    v1n = [f"v1:{r}" for r in V1 if f"v1:{r}" in ix]
    # prediction 1
    A = sub(C, P, K_)
    md += ["**cos(v_prog,d , v_plus,k)**（行 prog:d，列 plus:k）", ""] + mat_md(A, [p[3:] for p in P], [k[3:] for k in K_], {p[3:]: lay[p] for p in P}, {k[3:]: lay[k] for k in K_}) + [""]
    p1 = [int(np.argmax(A[i]) == i) for i in range(4)]
    p1c = [bool(near(P[i], K_[i])) for i in range(4)]
    j["P1_diag_is_row_max"] = p1
    j["P1_diag_comparable_layers"] = p1c
    j["P1_diag"], j["P1_offdiag_mean"] = [float(A[i, i]) for i in range(4)], float(A[~np.eye(4, dtype=bool)].mean())
    line = f"预测 1（k=d 时最高）：四个 d 里 {sum(p1)} 个成立（对角 {', '.join(f'{A[i, i]:+.2f}' for i in range(4))}；非对角平均 {j['P1_offdiag_mean']:+.2f}；对角格里注入层可比的 {sum(p1c)} 个）。"
    if hasU:
        AU = sub(CU, P, K_)
        j["P1U_diag_is_row_max"] = [int(np.argmax(AU[i]) == i) for i in range(4)]
        line += f" cosU：{sum(j['P1U_diag_is_row_max'])} 个成立（对角 {', '.join(f'{AU[i, i]:+.2f}' for i in range(4))}，非对角平均 {AU[~np.eye(4, dtype=bool)].mean():+.2f}）。"
    md += [line, ""]
    # v1 block + dist3 vs +d
    B = sub(C, v1n, v1n)
    md += ["**v1 规则向量两两 cos**", ""] + mat_md(B, [n[3:] for n in v1n], [n[3:] for n in v1n], {n[3:]: lay[n] for n in v1n}, None) + [""]
    if hasU:
        md += ["**v1 规则向量两两 cosU**", ""] + mat_md(sub(CU, v1n, v1n), [n[3:] for n in v1n], [n[3:] for n in v1n]) + [""]
    pairs = [(a, b) for i, a in enumerate(v1n) for b in v1n[i + 1:]]
    if "v1:constant" in ix and "v1:copy" in ix:
        cc = C[ix["v1:constant"], ix["v1:copy"]]
        top = max(pairs, key=lambda ab: C[ix[ab[0]], ix[ab[1]]])
        j["P2_cos_const_copy"], j["P2_is_top_pair"] = float(cc), bool(set(top) == {"v1:constant", "v1:copy"})
        j["P2_comparable_layers"] = bool(near("v1:constant", "v1:copy"))
        md += [f"预测 2（v_constant 和 v_copy 最近）：cos = {cc:+.2f}，{'是' if j['P2_is_top_pair'] else '不是'} v1 各对里最高的（最高的一对：{top[0][3:]} / {top[1][3:]} "
               f"{C[ix[top[0]], ix[top[1]]]:+.2f}）；注入层 {lay['v1:constant']} / {lay['v1:copy']}" + (f"；cosU = {CU[ix['v1:constant'], ix['v1:copy']]:+.2f}" if hasU else "") + "。", ""]
    if "v1:distribute_three" in ix:
        d3 = sub(C, ["v1:distribute_three"], P + K_)[0]
        diag = np.array([C[ix[P[i]], ix[K_[i]]] for i in range(4)])
        j["P3_max_cos_dist3_plusd"], j["P3_min_cos_prog_plus_same_d"] = float(d3.max()), float(diag.min())
        j["P3_holds"] = bool(d3.max() < diag.min())
        md += ["**cos(v_dist3 , +d 向量)**（dist3 注入层 L" + str(lay["v1:distribute_three"]) + "）：" +
               "，".join(f"{n[3:]} {x:+.2f}" for n, x in zip(P + K_, d3)) + "。",
               f"预测 3（v_dist3 离所有 +d 向量都远）：最大 {d3.max():+.2f}，对比 cos(prog:d, plus:d) 最小 {diag.min():+.2f} → {'成立' if j['P3_holds'] else '不成立'}" +
               (f"；cosU 最大 {sub(CU, ['v1:distribute_three'], P + K_)[0].max():+.2f}" if hasU else "") + "。", ""]
    eb = [n for n in names if n.startswith("eb:")]
    if eb and "v1:distribute_three" in ix:
        md += ["**E-B 的向量**：" + "；".join(f"cos({a[3:]}, dist3) = {C[ix[a], ix['v1:distribute_three']]:+.2f}（L{lay[a]} / L{lay['v1:distribute_three']}）" for a in eb) +
               (f"；cos(missing, perm3) = {C[ix['eb:missing'], ix['eb:perm3']]:+.2f}" if len(eb) == 2 else "") + "。", ""]
        j["eb_cos"] = {a: float(C[ix[a], ix["v1:distribute_three"]]) for a in eb}
    # prediction 4: cosine vs cross-injection
    ip = items_path(m)
    if ip:
        df = pd.read_csv(ip, dtype={"matrix": str})
        lp, ans = df[LP].to_numpy(), df.answer.to_numpy().astype(int)
        df["correct"] = df.top_is_digit.astype(bool) & (lp.argmax(1) == ans)
        S2 = sub(C, ["v2:" + v for v in V2], ["v2:" + v for v in V2])
        res = {}
        for a in (1.0, 3.0):
            E = effect_matrix(df, "v2", V2, lambda x: x, V2, a)
            res[f"v2_alpha{a:g}"] = mantel(S2, E)
            if hasU:
                res[f"v2_alpha{a:g}_cosU"] = mantel(sub(CU, ["v2:" + v for v in V2], ["v2:" + v for v in V2]), E)
            if a == 3.0:
                md += ["**交叉注入增量（α=3，行 = 注入的向量，列 = 目标任务的打乱题；留出题少于 10 道的目标留空）**", ""] + mat_md(E, V2, V2) + [""]
        r1 = [r for r in V1 if f"v1:{r}" in ix]
        E1 = effect_matrix(df, "v1", r1, lambda x: f"fv:{x}", r1, 1.0)
        res["v1_alpha1"] = mantel(sub(C, ["v1:" + r for r in r1], ["v1:" + r for r in r1]), E1, seed=1)
        j["P4"] = {k: {"spearman": v[0], "p_mantel": v[1], "n_cells": v[2]} for k, v in res.items()}
        md += ["预测 4（余弦和交叉注入增量正相关；非对角元上的 Spearman，p 来自置换向量标签 5000 次）：" +
               "；".join(f"{k}: ρ = {v[0]:+.2f}，p = {v[1]:.3f}，{v[2]} 格" if v[0] == v[0] else f"{k}: 格子不够" for k, v in res.items()) + "。", ""]
    J[m] = j
open(os.path.join(RES, "ED_summary.md"), "w").write("\n".join(md))
json.dump(J, open(os.path.join(RES, "ED_summary.json"), "w"), indent=1)
print("\n".join(md)[:3000])
