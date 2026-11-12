"""What the model answers when the transplant head set gets constant content (p7, 2026-11-09).

    python -I p7/swap_const_distribution.py [results_dir] [out_dir]
    defaults: <experiment>/results and <experiment>/stats/p7

Reads only transplant2.py outputs already on disk (no model, no server):
  results/v2_transplant (3B) and results/Qwen2.5-{7B,14B,32B}/v2_transplant: transplant_items.csv, items.json.
Items (Webb Fig. 2d, 100 per scale; 3B and 7B each have their own set, 14B and 32B share one): distribute_three
context, query row (a+d, a+2d, ?). The dist3 answer is a, the progression answer a+3d; the constant rule predicts
nothing on these items because the two query cells differ (checked with rpm_gen.predict).
Interventions (transplant2.py): swap_const = head set H (union of the top heads of prog,d and of dist3), last-token
head outputs replaced by constant mean + alpha * (constant mean - dist3 mean). References: none, swap (same heads,
prog,d means, same formula), swap_rand (|H| random heads, prog,d means).
Top-1 classes: a+3d, a, a+2d (last query cell), a+d (first query cell), other. a+d and a+2d are derived from
a_dist3 and d and checked against the query row in items.json and the last line of every prompt; a+3d and a are
checked against transplant2.py's own `follow` column. "other" is split into the arithmetic answer 2a+3d (when it
is one digit), other digits and non-digit tokens. Only P(a) and P(a+3d) were stored, so P(a+2d) is not available.
Statistics, as in stats_analysis.py: Wilson 95% intervals over items. The 100 items reuse 33-35 distinct matrices
(in full_K0, items with the same matrix have the same prompt), so the item-level shares also get a cluster
bootstrap over matrices (2000 resamples), and there is a matrix-level version: the plurality class of each
matrix's items (ties counted apart), share of matrices with each class, Wilson interval over matrices.
Paired tests on "top-1 = a+2d", swap_const against none (alpha 0) / swap_rand / swap (same alpha), at alpha 0.5 and
2 in full_K2 and corrupted: exact McNemar over items and exact sign test over matrices (per-matrix share
difference). Holm within each model, separately for its 12 item-level and its 12 matrix-level tests.
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(EXP, "results")
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(EXP, "stats", "p7")
os.makedirs(out, exist_ok=True)
sys.dont_write_bytecode = True                     # import the generator without writing a .pyc next to it
sys.path.insert(0, EXP)
import rpm_gen as G  # noqa: E402

SIZES = [("3B", "."), ("7B", "Qwen2.5-7B"), ("14B", "Qwen2.5-14B"), ("32B", "Qwen2.5-32B")]
CTXS = ["full_K2", "corrupted", "full_K0"]
CTX_ZH = {"full_K2": "完整 K=2", "corrupted": "置灰", "full_K0": "完整 K=0"}
IVS = ["swap_const", "none", "swap", "swap_rand"]
ALPHAS = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0]
CLS = ["a+3d", "a", "a+2d", "a+d", "other"]
FOCUS_CTX, FOCUS_A = ["full_K2", "corrupted"], [0.5, 2.0]
REFS = ["none", "swap_rand", "swap"]
Z = 1.959963984540054
B = 2000
rng = np.random.default_rng(0)


def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    den = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / den
    h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def mcnemar(a, b):
    """a, b: boolean arrays on the same items. Discordant counts and exact two-sided p."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return n10, n01, p


def fmt_ci(t):
    p, l, u = t
    return f"{100 * p:.0f}% [{100 * l:.0f}%, {100 * u:.0f}%]"


def fmt_p(p):
    return "< 0.001" if p < 1e-3 else f"{p:.3f}"


def ag(a):
    return f"{a:g}"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else float(f"{float(x):.6g}")          # 6 significant digits (keeps small p)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ---------- load, check, classify ----------
def check_items(t, items):
    """a+d, a+2d derived from a_dist3 and d against items.json's query row, every prompt and the generator."""
    assert len(items) == 100 and sorted(t.item.unique()) == list(range(len(items)))
    per = t.groupby("item")[["d", "a_dist3", "a_prog"]].agg(["min", "max"])
    ok = {"csv_matches_items_json": 0, "query_row_is_a+d_a+2d": 0, "prompt_last_line_is_query_row": 0,
          "generator_constant_none_prog_a+3d_dist3_a": 0}
    for i, x in enumerate(items):
        m, a, d = x["matrix"], x["a_d3"], x["d"]
        r = per.loc[i]
        if all(r[(c, "min")] == r[(c, "max")] for c in ("d", "a_dist3", "a_prog")) and \
                (r[("d", "min")], r[("a_dist3", "min")], r[("a_prog", "min")]) == (d, a, x["a_pr"]):
            ok["csv_matches_items_json"] += 1
        if m[2] == [a + d, a + 2 * d, a] and x["a_pr"] == a + 3 * d and d != 0 and all(G.ok(a + k * d) for k in range(4)):
            ok["query_row_is_a+d_a+2d"] += 1
        if len(x["ctx"]) == 3 and all(p.endswith(f"[{a + d}] [{a + 2 * d}] [") for p in x["ctx"].values()):
            ok["prompt_last_line_is_query_row"] += 1
        q, ctx = m[2][:2], m[:2]
        if G.predict("constant", q, ctx) is None and G.predict("progression", q, ctx) == a + 3 * d and \
                G.predict("distribute_three", q, ctx) == a and G.matrix_rules(ctx) == ["distribute_three"]:
            ok["generator_constant_none_prog_a+3d_dist3_a"] += 1
    for k, v in ok.items():
        assert v == len(items), (k, v)
    return ok


def classify(t):
    a, d = t.a_dist3.to_numpy(int), t.d.to_numpy(int)
    top = t.top.to_numpy(str)
    vals = {"a+3d": a + 3 * d, "a": a, "a+2d": a + 2 * d, "a+d": a + d}   # pairwise distinct since d != 0
    cls = np.full(len(t), "other", dtype=object)
    for c, v in vals.items():
        cls[top == v.astype(str)] = c
    ar = 2 * a + 3 * d                                                     # arithmetic answer (a+d) + (a+2d)
    is_ar = (ar >= 1) & (ar <= 9) & (top == ar.astype(str))
    is_dig = np.isin(top, [str(k) for k in range(10)])
    kind = np.where(cls != "other", "", np.where(is_ar, "arith", np.where(is_dig, "digit", "nondigit")))
    t = t.assign(cls=cls, other_kind=kind)
    assert ((t.cls == "a+3d") == (t.follow == "prog")).all() and ((t.cls == "a") == (t.follow == "dist3")).all()
    return t


def cell(g, mk, by_d=False):
    """One (context, intervention, alpha) slice, one row per item."""
    n = len(g)
    assert n == 100 and g.item.is_unique
    k = {c: int((g.cls == c).sum()) for c in CLS}
    e = {"n": n, "counts": k, "share": {c: wilson(k[c], n) for c in CLS}}
    kc = k["a+d"] + k["a+2d"]
    e["copy_query_cell"] = {"count": kc, "share": wilson(kc, n)}
    e["other_kinds"] = {kk: int((g.other_kind == kk).sum()) for kk in ("arith", "digit", "nondigit")}
    X = pd.crosstab(g.item.map(mk), g.cls).reindex(columns=CLS, fill_value=0)
    sizes, Xa, nm = X.sum(axis=1).to_numpy(), X.to_numpy(), len(X)
    mx = Xa.max(1)
    win = np.where((Xa == mx[:, None]).sum(1) == 1, Xa.argmax(1), -1)
    maj = {c: int((win == j).sum()) for j, c in enumerate(CLS)}
    maj["tie"] = int((win == -1).sum())
    e["matrix"] = {"n_matrices": nm, "plurality": maj, "share": {c: wilson(maj[c], nm) for c in CLS + ["tie"]},
                   "strict_majority": {c: int((2 * Xa[:, j] > sizes).sum()) for j, c in enumerate(CLS)}}
    idx = rng.integers(0, nm, (B, nm))                                     # cluster bootstrap over matrices
    den = sizes[idx].sum(1)
    e["cluster_boot"] = {c: list(np.percentile(Xa[idx, j].sum(1) / den, [2.5, 97.5])) for j, c in enumerate(CLS)}
    cq = Xa[:, CLS.index("a+d")] + Xa[:, CLS.index("a+2d")]
    e["copy_query_cell"]["cluster_boot"] = list(np.percentile(cq[idx].sum(1) / den, [2.5, 97.5]))
    if by_d:
        e["by_d"] = {f"{d:+d}": {"n": int((g.d == d).sum()), **{c: int(((g.d == d) & (g.cls == c)).sum()) for c in CLS}}
                     for d in (-2, -1, 1, 2)}
    return e


def possible_matrices():
    """Every query matrix gen_ambiguous('distribute_three', 'progression') can produce (enumerated, same filters)."""
    sp = set()
    for d in (-2, -1, 1, 2):
        for a in range(G.LO, G.HI + 1):
            if not all(G.ok(a + k * d) for k in range(4)):
                continue
            q_row = [a + d, a + 2 * d, a]
            others = [q_row[1:] + q_row[:1], q_row[2:] + q_row[:2]]
            for o in (others, others[::-1]):
                m = o + [q_row]
                if G.make_item("distribute_three", m, alt="progression") is not None:
                    sp.add("|".join("".join(map(str, r)) for r in m))
    return sp


SPACE = possible_matrices()
J = {"meta": {}, "cells": {}, "tests": {}}
C, T, META = {}, {}, {}
for name, sub in SIZES:
    d_ = os.path.join(root, sub, "v2_transplant")
    f_csv, f_js = os.path.join(d_, "transplant_items.csv"), os.path.join(d_, "items.json")
    t = pd.read_csv(f_csv, dtype={"top": str}, keep_default_na=False)
    items = json.load(open(f_js))["items"]
    ok = check_items(t, items)
    t = classify(t[t.intervention.isin(IVS)].copy())
    mk = {i: "|".join("".join(map(str, r)) for r in x["matrix"]) for i, x in enumerate(items)}
    sizes_ = pd.Series(mk).value_counts()
    assert set(sizes_.index) <= SPACE
    full_k0_same = all(len({items[i]["ctx"]["full_K0"] for i in mk if mk[i] == m}) == 1 for m in sizes_.index)
    META[name] = {"dir": os.path.relpath(d_, EXP), "sha256_transplant_items_csv": sha(f_csv), "sha256_items_json": sha(f_js),
                  "n_items": len(items), "n_matrices": int(len(sizes_)), "n_query_rows_a_d": len({(x["a_d3"], x["d"]) for x in items}),
                  "items_per_matrix": {int(k): int(v) for k, v in sizes_.value_counts().sort_index().items()},
                  "full_K0_prompt_identical_within_matrix": full_k0_same,
                  "n_items_with_one_digit_arithmetic_answer": int(sum(G.ok(2 * x["a_d3"] + 3 * x["d"]) for x in items)),
                  "checks_passed": ok}
    C[name] = {}
    for ctx in CTXS:
        C[name][ctx] = {}
        for iv in IVS:
            C[name][ctx][iv] = {}
            for al in ([0.0] if iv == "none" else ALPHAS):
                g = t[(t.context == ctx) & (t.intervention == iv) & (t.alpha == al)]
                C[name][ctx][iv][ag(al)] = cell(g, mk, by_d=(iv == "swap_const"))

    def flag(ctx, iv, al):
        g = t[(t.context == ctx) & (t.intervention == iv) & (t.alpha == al)].set_index("item").sort_index()
        return g.cls == "a+2d"

    tests = []
    for ctx in FOCUS_CTX:
        for al in FOCUS_A:
            x = flag(ctx, "swap_const", al)
            for ref in REFS:
                ral = 0.0 if ref == "none" else al
                y = flag(ctx, ref, ral)
                assert (x.index == y.index).all()
                n10, n01, p = mcnemar(x.values, y.values)
                dm = (x.astype(float) - y.astype(float)).groupby(x.index.map(mk)).mean()
                pos, neg = int((dm > 0).sum()), int((dm < 0).sum())
                pm = stats.binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0
                tests.append({"context": ctx, "alpha": al, "reference": ref, "reference_alpha": ral,
                              "swap_const_a+2d": wilson(int(x.sum()), len(x)), "reference_a+2d": wilson(int(y.sum()), len(y)),
                              "n10": n10, "n01": n01, "p_item_exact": p, "n_matrices": len(dm), "matrices_pos": pos,
                              "matrices_neg": neg, "p_matrix_sign": pm})
    for r, q in zip(tests, holm([r["p_item_exact"] for r in tests])):
        r["p_item_holm"] = float(q)
    for r, q in zip(tests, holm([r["p_matrix_sign"] for r in tests])):
        r["p_matrix_holm"] = float(q)
    T[name] = tests

names = [n for n, _ in SIZES]
same_1432 = META["14B"]["sha256_items_json"] == META["32B"]["sha256_items_json"]


# ---------- numbers for the summary (each sentence's claim is checked here) ----------
def cnt(sc, ctx, iv, al, c):
    return C[sc][ctx][iv][ag(al)]["counts"][c]


def pc(sc, ctx, iv, al, c):
    return 100 * cnt(sc, ctx, iv, al, c) / C[sc][ctx][iv][ag(al)]["n"]


def rng_(vals):
    lo, hi = min(vals), max(vals)
    return f"{lo:.0f}%" if round(lo) == round(hi) else f"{lo:.0f}–{hi:.0f}%"


def slash(ctx, iv, al, c):
    return " / ".join(f"{pc(s, ctx, iv, al, c):.0f}%" for s in names)


focus = [(s, ctx, al) for ctx in FOCUS_CTX for al in FOCUS_A for s in names]
for s, ctx, al in focus:                     # claim: a+2d is the most frequent answer in every focus cell
    k = C[s][ctx]["swap_const"][ag(al)]["counts"]
    assert max(k, key=k.get) == "a+2d", (s, ctx, al, k)
big_a = [(s, ctx, al) for s, ctx, al in focus if pc(s, ctx, "swap_const", al, "a") >= 5]
big_ad = [(s, ctx, al) for s, ctx, al in focus if pc(s, ctx, "swap_const", al, "a+d") >= 5]
rest_max = max(cnt(s, ctx, "swap_const", al, c) for s, ctx, al in focus for c in ("a+3d", "other"))
where = lambda lst, c: ("、".join(f"{s} {CTX_ZH[ctx]} α={ag(al)}（{pc(s, ctx, 'swap_const', al, c):.0f}%）" for s, ctx, al in lst)
                        if lst else "没有")
swap_a3 = [pc(s, ctx, "swap", 2.0, "a+3d") for s in names for ctx in FOCUS_CTX]
ctrl_a_k2 = [pc(s, "full_K2", iv, al, "a") for s in names for iv, al in (("none", 0.0), ("swap_rand", 0.5), ("swap_rand", 2.0))]
ctrl_a2d_k2 = [pc(s, "full_K2", iv, al, "a+2d") for s in names for iv, al in (("none", 0.0), ("swap_rand", 0.5), ("swap_rand", 2.0), ("swap", 0.5), ("swap", 2.0))]
ctrl_a2d_cor = [pc(s, "corrupted", iv, al, "a+2d") for s in names for iv, al in (("none", 0.0), ("swap_rand", 0.5), ("swap_rand", 2.0))]
swap_a2d_cor = [pc(s, "corrupted", "swap", al, "a+2d") for s in names for al in FOCUS_A]
max_holm = max(max(r["p_item_holm"], r["p_matrix_holm"]) for s in names for r in T[s])
mshare = lambda s, ctx, al: (C[s][ctx]["swap_const"][ag(al)]["matrix"]["plurality"]["a+2d"]
                             / C[s][ctx]["swap_const"][ag(al)]["matrix"]["n_matrices"])
rest_cells = [x for x in focus if x != ("32B", "full_K2", 0.5)]
mat_a2d = [100 * mshare(*x) for x in rest_cells]
low = min(rest_cells, key=lambda x: mshare(*x))
mlow, m32 = C[low[0]][low[1]]["swap_const"][ag(low[2])]["matrix"], C["32B"]["full_K2"]["swap_const"]["0.5"]["matrix"]
mlist = lambda m: "、".join(f"{'平票' if c == 'tie' else c} {m['plurality'][c]} 个" for c in ["a+2d", "a", "a+3d", "a+d", "other", "tie"]
                           if m["plurality"][c]).replace("other", "其他")
a0_big = [pc(s, ctx, "swap_const", 0.0, "a") for s in ("14B", "32B") for ctx in ("full_K2", "full_K0")]
a0_small = [pc(s, ctx, "swap_const", 0.0, "a+2d") for s in ("3B", "7B") for ctx in ("full_K2", "full_K0")]
assert min(a0_big) > 50 and min(a0_small) > 50
nmat = sorted({META[s]["n_matrices"] for s in names})

summary = [
    f"- 同一组移植头换成 constant 的均值内容（swap_const）后，模型主要答查询行的最后一格 a+2d。每格 100 题，依次是 3B / 7B / 14B / 32B："
    f"完整 K=2 时 α=0.5 为 {slash('full_K2', 'swap_const', 0.5, 'a+2d')}，α=2 为 {slash('full_K2', 'swap_const', 2.0, 'a+2d')}；"
    f"置灰时 α=0.5 为 {slash('corrupted', 'swap_const', 0.5, 'a+2d')}，α=2 为 {slash('corrupted', 'swap_const', 2.0, 'a+2d')}。"
    f"32B 完整 K=2 α=0.5 的区间是 {fmt_ci(C['32B']['full_K2']['swap_const']['0.5']['share']['a+2d'])}。",
    f"- 其余答案（这 16 格里占 5% 以上的）：dist3 的答案 a 有 {where(big_a, 'a')}；查询行第一格 a+d 有 {where(big_ad, 'a+d')}；"
    f"a+3d 和“其他”每格最多 {rest_max} 题。",
    f"- 对照：同一组头换 progression 内容（swap）时答 a+3d（α=2 为 {rng_(swap_a3)}）；随机头（swap_rand）和不干预时，完整 K=2 答 a {rng_(ctrl_a_k2)}。"
    f"完整 K=2 里三种对照答 a+2d 的都是 {rng_(ctrl_a2d_k2)}；置灰时不干预和 swap_rand 是 {rng_(ctrl_a2d_cor)}，swap 是 {rng_(swap_a2d_cor)}。"
    f"swap_const 答 a+2d 比三种对照都多，题级 McNemar 和矩阵级符号检验各 12 个（每个模型内 Holm），最大的校正后 p 是 {max_holm:.1e}。",
    f"- 按矩阵聚合（每个规模 {nmat[0]}–{nmat[-1]} 个不同矩阵，每个矩阵取多数答案）结论相同：其余 15 格里多数答案是 a+2d 的矩阵占 {rng_(mat_a2d)}，"
    f"最低的是 {low[0]} {CTX_ZH[low[1]]} α={ag(low[2])}（{mlist(mlow)}，共 {mlow['n_matrices']} 个）；"
    f"32B 完整 K=2 α=0.5 是 {mlist(m32)}（共 {m32['n_matrices']} 个）。",
    f"- α=0（只换成 constant 均值，不加差向量）时，完整上下文（K=2 和 K=0）里 14B、32B 仍答 a（{rng_(a0_big)}），3B、7B 已经答 a+2d（{rng_(a0_small)}）。",
    "- constant 规则在这些题上没有合法答案（查询行两格不相等）。a+2d 相当于“照抄前一格”，copy 规则 [x, y, y] 也给这个答案；"
    "移植实验里没有换成 copy 内容的条件，这批数据分不开这两种读法。文件里只存了 P(a) 和 P(a+3d)，P(a+2d) 算不了，这里只看 top-1。",
]

# ---------- markdown ----------
md = ["# swap_const：移植头换成 constant 内容时，模型答什么（p7）\n"]
md += summary
md.append("")
md.append("脚本 `p7/swap_const_distribution.py`，数值 `stats/p7/swap_const_distribution.json`。只读 `transplant_items.csv` 和 `items.json`，不需要模型。\n")
md.append("## 做法\n")
md.append(f"- 题目：Webb 图 2d 型歧义题，每个规模 100 题（3B、7B 各一批；14B 和 32B 是同一批，`items.json` 哈希{'相同' if same_1432 else '不同'}）。"
          "上下文是 dist3，查询行是 (a+d, a+2d, ?)：dist3 的答案是 a，progression 的答案是 a+3d。"
          "两格不相等，`rpm_gen.predict` 对 constant 在四个规模的 400 道题上都返回 None。")
md.append("- swap_const：移植用的那组头 H（prog,d 和 dist3 各自选出的头的并集，随 d 变），最后一个 token 的头输出换成 constant 均值 + α ×（constant 均值 − dist3 均值）。"
          "对照：none（不干预，只有 α=0），swap（同一组头，prog,d 均值，公式相同），swap_rand（|H| 个随机头，prog,d 均值）。")
md.append("- 分类：top-1 token 分成 a+3d、a、a+2d（查询行最后一格）、a+d（查询行第一格）、其他。a+d、a+2d 由 a_dist3 和 d 算出，"
          "和 `items.json` 的查询行、每条提示的最后一行逐题核对一致；a+3d、a 和 `transplant2.py` 自己的 follow 列逐行一致。d ≠ 0，四个值两两不同。"
          "“其他”在 json 里再拆成算术答案 2a+3d（一位数时）、别的数字、非数字 token。")
nm_list = "，".join(f"{s} {META[s]['n_matrices']} 个" for s in names)
n_qrows = len({m.split("|")[2] for m in SPACE})                  # the third row (a+d, a+2d, a) fixes (a, d)
md.append(f"- 区间：比例是 Wilson 95% 区间（以题为单位）。100 题只用了 {nmat[0]}–{nmat[-1]} 个不同矩阵"
          f"（{nm_list}；生成器一共只能出 {len(SPACE)} 个这样的矩阵，查询行 (a, d) 有 {n_qrows} 种），"
          "完整 K=0 时同一矩阵的提示完全相同，所以另给按矩阵整块重抽的 bootstrap 区间（2000 次），以及按矩阵聚合的版本："
          "每个矩阵取它那几题里最多的那一类作多数答案，并列算平票，报告多数答案是各类的矩阵占比，Wilson 区间以矩阵为单位。")
md.append("- 检验：结果是“top-1 = a+2d”。swap_const 和三种对照（none 用 α=0，另两种用相同 α）在完整 K=2、置灰 × α=0.5、2 上逐题配对比较。"
          "题级用精确 McNemar，矩阵级用逐矩阵比例差的精确符号检验；每个模型内部题级 12 个、矩阵级 12 个，各自一组做 Holm 校正。\n")

md.append("## 1. swap_const 的答案分布（题级，每格 100 题）\n")
md.append("[ ] 内是 Wilson 95% 区间；“a+2d 按矩阵重抽”是对矩阵做 cluster bootstrap 的 95% 区间；最后一列是 a+d 和 a+2d 合起来（抄查询行的某一格）。\n")
md.append("| 上下文 | α | 规模 | a+3d | a | a+2d | a+2d 按矩阵重抽 | a+d | 其他 | 抄查询行一格 |")
md.append("|---|---|---|---|---|---|---|---|---|---|")
for ctx in FOCUS_CTX:
    for al in FOCUS_A:
        for s in names:
            e = C[s][ctx]["swap_const"][ag(al)]
            cb = e["cluster_boot"]["a+2d"]
            md.append(f"| {CTX_ZH[ctx]} | {ag(al)} | {s} | " + " | ".join(fmt_ci(e["share"][c]) for c in ("a+3d", "a", "a+2d")) +
                      f" | [{100 * cb[0]:.0f}%, {100 * cb[1]:.0f}%] | {fmt_ci(e['share']['a+d'])} | {fmt_ci(e['share']['other'])} | "
                      f"{fmt_ci(e['copy_query_cell']['share'])} |")
md.append("")

md.append("## 2. swap_const 按矩阵聚合（多数答案是各类的矩阵占比）\n")
md.append("每个矩阵取它那几题的多数答案（并列算平票）。[ ] 内是以矩阵为单位的 Wilson 95% 区间，括号里是矩阵数。\n")
md.append("| 上下文 | α | 规模 | 矩阵数 | a+3d | a | a+2d | a+d | 其他 | 平票 |")
md.append("|---|---|---|---|---|---|---|---|---|---|")
for ctx in FOCUS_CTX:
    for al in FOCUS_A:
        for s in names:
            m = C[s][ctx]["swap_const"][ag(al)]["matrix"]
            md.append(f"| {CTX_ZH[ctx]} | {ag(al)} | {s} | {m['n_matrices']} | " +
                      " | ".join(f"{fmt_ci(m['share'][c])}（{m['plurality'][c]}）" for c in CLS + ["tie"]) + " |")
strict_diff = [(s, ctx, al) for s, ctx, al in focus
               if C[s][ctx]["swap_const"][ag(al)]["matrix"]["strict_majority"]["a+2d"] != C[s][ctx]["swap_const"][ag(al)]["matrix"]["plurality"]["a+2d"]]
md.append("")
md.append("改用严格过半（某一类占这个矩阵的题数一半以上）时，a+2d 的矩阵数" +
          ("在这 16 格里都不变。" if not strict_diff else "有变化的格子：" + "，".join(
              f"{s} {CTX_ZH[ctx]} α={ag(al)} {C[s][ctx]['swap_const'][ag(al)]['matrix']['plurality']['a+2d']} → "
              f"{C[s][ctx]['swap_const'][ag(al)]['matrix']['strict_majority']['a+2d']}" for s, ctx, al in strict_diff) + "。") + "\n")

md.append("## 3. 对照：none、swap、swap_rand（题级，每格 100 题）\n")
md.append("最后一列是按矩阵的多数答案计数，依次是 a+3d / a / a+2d / a+d / 其他 / 平票。\n")
md.append("| 上下文 | 规模 | 干预 | α | a+3d | a | a+2d | a+d | 其他 | 矩阵多数 |")
md.append("|---|---|---|---|---|---|---|---|---|---|")
for ctx in FOCUS_CTX:
    for s in names:
        for iv, al in [("none", 0.0)] + [(iv, al) for iv in ("swap", "swap_rand") for al in FOCUS_A]:
            e = C[s][ctx][iv][ag(al)]
            mp = e["matrix"]["plurality"]
            md.append(f"| {CTX_ZH[ctx]} | {s} | {iv} | {ag(al)} | " + " | ".join(fmt_ci(e["share"][c]) for c in CLS) +
                      f" | {' / '.join(str(mp[c]) for c in CLS + ['tie'])}（{e['matrix']['n_matrices']}） |")
md.append("")

md.append("## 4. 配对检验：答 a+2d 的比例，swap_const 对三种对照\n")
md.append("p 依次是对 none / swap_rand / swap，Holm 校正后（每个模型内题级 12 个一组、矩阵级 12 个一组）。题级的 n10 / n01 是只有 swap_const 答 a+2d / 只有对照答 a+2d 的题数；"
          "矩阵级的 + / − 是 swap_const 的 a+2d 比例高于 / 低于对照的矩阵数。\n")
md.append("| 规模 | 上下文 | α | swap_const | none | swap_rand | swap | 题级 n10 / n01（对 none ; swap_rand ; swap） | 题级 p | 矩阵级 + / −（同上） | 矩阵级 p |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|")
for s in names:
    for ctx in FOCUS_CTX:
        for al in FOCUS_A:
            rs = {r["reference"]: r for r in T[s] if r["context"] == ctx and r["alpha"] == al}
            md.append(f"| {s} | {CTX_ZH[ctx]} | {ag(al)} | {100 * rs['none']['swap_const_a+2d'][0]:.0f}% | " +
                      " | ".join(f"{100 * rs[r]['reference_a+2d'][0]:.0f}%" for r in REFS) + " | " +
                      " ; ".join(f"{rs[r]['n10']} / {rs[r]['n01']}" for r in REFS) + " | " +
                      " / ".join(fmt_p(rs[r]["p_item_holm"]) for r in REFS) + " | " +
                      " ; ".join(f"{rs[r]['matrices_pos']} / {rs[r]['matrices_neg']}" for r in REFS) + " | " +
                      " / ".join(fmt_p(rs[r]["p_matrix_holm"]) for r in REFS) + " |")
md.append("")

md.append("## 附录 A. 所有上下文和 α 的逐题计数\n")
md.append("格内依次是 a+3d / a / a+2d / a+d / 其他 的题数，每格 100 题（Wilson 区间在 json 里）。完整 K=0 时同一矩阵的提示相同，"
          "题级计数等于把每个矩阵按题数加权，看那一列以附录 B 为准。\n")
md.append("| 规模 | 上下文 | 干预 | " + " | ".join(f"α={ag(a)}" for a in ALPHAS) + " |")
md.append("|---|---|---|" + "---|" * len(ALPHAS))
for s in names:
    for ctx in CTXS:
        for iv in IVS:
            cells = [("/".join(str(C[s][ctx][iv][ag(a)]["counts"][c]) for c in CLS) if ag(a) in C[s][ctx][iv] else "") for a in ALPHAS]
            md.append(f"| {s} | {CTX_ZH[ctx]} | {iv} | " + " | ".join(cells) + " |")
md.append("")
md.append("## 附录 B. 所有上下文和 α 的矩阵级多数答案\n")
md.append("格内依次是多数答案为 a+3d / a / a+2d / a+d / 其他 / 平票 的矩阵数（3B 共 35 个矩阵，7B、14B、32B 各 33 个）。\n")
md.append("| 规模 | 上下文 | 干预 | " + " | ".join(f"α={ag(a)}" for a in ALPHAS) + " |")
md.append("|---|---|---|" + "---|" * len(ALPHAS))
for s in names:
    for ctx in CTXS:
        for iv in IVS:
            cells = [("/".join(str(C[s][ctx][iv][ag(a)]["matrix"]["plurality"][c]) for c in CLS + ["tie"]) if ag(a) in C[s][ctx][iv] else "")
                     for a in ALPHAS]
            md.append(f"| {s} | {CTX_ZH[ctx]} | {iv} | " + " | ".join(cells) + " |")
md.append("")
oth = {s: {k: sum(C[s][ctx]["swap_const"][ag(al)]["other_kinds"][k] for ctx in CTXS for al in ALPHAS) for k in ("arith", "digit", "nondigit")}
       for s in names}
md.append("swap_const 全部 21 格（3 种上下文 × 7 个 α）里“其他”的构成，依次是算术答案 2a+3d / 别的数字 / 非数字 token："
          + "，".join(f"{s} {oth[s]['arith']} / {oth[s]['digit']} / {oth[s]['nondigit']}" for s in names) + "。\n")

open(os.path.join(out, "swap_const_distribution.md"), "w").write("\n".join(md) + "\n")

J["meta"] = {
    "script": "p7/swap_const_distribution.py", "inputs": META, "items_14B_32B_identical": same_1432,
    "classes": {"a+3d": "progression answer (a_prog)", "a": "dist3 answer (a_dist3)", "a+2d": "last query cell",
                "a+d": "first query cell", "other": "anything else (other_kinds: arith = 2a+3d when one digit, digit, nondigit)"},
    "query_row": "(a+d, a+2d, ?), checked against items.json matrix[2] and the last prompt line of every context",
    "constant_rule": "no valid answer on these items (query cells differ); rpm_gen.predict('constant') is None for all",
    "share": "(p, wilson_lo, wilson_hi) over items; cluster_boot = 2.5/97.5 percentiles, 2000 resamples of matrices",
    "matrix_level": "items grouped by their 3x3 matrix; plurality class per matrix, ties counted as 'tie'; share = (p, lo, hi) Wilson over matrices; "
                    "strict_majority = matrices where the class has more than half of that matrix's items",
    "tests": "outcome top-1 == a+2d; swap_const vs none (alpha 0) / swap_rand / swap (same alpha), contexts full_K2 and corrupted, alpha 0.5 and 2; "
             "item level exact McNemar, matrix level exact sign test on per-matrix share differences; Holm within model, "
             "item-level family of 12 and matrix-level family of 12 separately",
    "not_available": "P(a+2d) and P(a+d): transplant_items.csv stores only p_dist3, p_prog and the top-1 token",
    "bootstrap": {"B": B, "seed": 0},
}
J["cells"], J["tests"] = C, T
J["summary_zh"] = summary
json.dump(jsonable(J), open(os.path.join(out, "swap_const_distribution.json"), "w"), indent=1, ensure_ascii=False)
print("\n".join(md))
