"""P7 heldout_v2_strict (11/09): robustness of the held-out v2 comparisons (stats_analysis.py section F2).

usage: python p7/heldout_v2_strict.py [<results dir> [<stats dir>]]        defaults: ../results and ../stats
writes <stats dir>/p7/heldout_v2_strict.md and .json. Reads only
  <results>/srvA_1108/Qwen2.5-<size>/stats_eval/items.csv.gz   stats_eval.py on srvA (log P of the ten digits per item, cond)
  <stats>/stats.json                                          F2's published numbers, for the side-by-side comparison

Definitions are those of stats_analysis.py section F: only items the model solves in full context; correct = top-1
token is the answer digit; margin = log P(answer) - max log P(other digit) (nats). Paired accuracy differences: exact
sign test on the per-item differences (= exact McNemar for 0/1 pairs); paired margin differences: Wilcoxon signed-rank;
percentile bootstrap 95% intervals, 2000 resamples. Every interval here draws from its own default_rng(0), so it does not
depend on call order; stats_analysis.py draws all its intervals from one stream, so the item-level intervals recomputed
here differ from the published F2 ones by Monte Carlo error only (point estimates and p values are asserted equal).

(a)  prog:<d> vs prog:pooled at alpha 3 on the prog:<d> targets (left half of F2), on the strict subset
     (seen_as_shot False: the query matrix never occurred as a solved shot in prog_succ.py's train / valid prompts of
     that d), on its complement, and on all items.
(a') supplementary, same comparison: the 167 held-out progression matrices have only 18 distinct query rows (q0, q1);
     cluster bootstrap by query row and query-level tests (on all items and on the strict subset).
(b)  +k task (right half of F2): prog:<k> vs the mean of the three other prog:<d'> on plus:<k> prompts, alpha 3. A +k
     prompt is six shuffled-label rows [x] [y] plus the query [q] [, answer q + k; prompts are clustered by (k, q).
     Cluster bootstrap (clusters resampled with replacement, item-weighted mean), k-stratified cluster bootstrap as a
     sensitivity check, one-way ANOVA intraclass correlation, design effect = (cluster / item bootstrap SD)^2,
     query-level exact sign test on the per-(k, q) mean accuracy difference, Wilcoxon on the per-(k, q) mean margin
     difference.
Holm: within each model over the 8 tests of this file: (a) strict acc + margin; (a') query rows, all items and strict,
acc + margin; (b) (k, q) level acc + margin. Rows of the seen-as-shot complement are descriptive (intervals, no p).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "results")
sdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(BASE, "stats")
out = os.path.join(sdir, "p7")
os.makedirs(out, exist_ok=True)
SRVA = os.path.join(root, "srvA_1108")
SIZES = ["3B", "7B", "14B", "32B"]
LPS = [f"lp{d}" for d in range(10)]
DS_ = ["-2", "-1", "+1", "+2"]
ALPHA = 3.0
B = 2000
Z = 1.959963984540054


# ---------- helpers copied from stats_analysis.py (same definitions) ----------
def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    den = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / den
    h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return float(p), float(max(0.0, c - h)), float(min(1.0, c + h))


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def load_items(name):
    df = pd.read_csv(os.path.join(SRVA, f"Qwen2.5-{name}", "stats_eval", "items.csv.gz"), dtype={"matrix": str})
    lp, ans = df[LPS].to_numpy(), df.answer.to_numpy().astype(int)
    i = np.arange(len(df))
    oth = lp.copy()
    oth[i, ans] = -np.inf
    df["margin"] = lp[i, ans] - oth.max(1)
    df["correct"] = df.top_is_digit.astype(bool) & (lp.argmax(1) == ans)
    return df


def item_table(df, task, target, alpha):
    """(correct, margin, seen_as_shot) as items x conditions, items solved in full context only."""
    d = df[(df.task == task) & (df.target == target) & (df.alpha == alpha) & df.full_correct.astype(bool)]
    C = d.pivot(index="item", columns="cond", values="correct").astype(float)
    M = d.pivot(index="item", columns="cond", values="margin")
    S = d.groupby("item").seen_as_shot.first().astype(bool)
    return C, M, S


# ---------- bootstrap and tests ----------
def summ(bs, x):
    return {"mean": float(np.mean(x)), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
            "sd": float(np.std(bs, ddof=1))}


def boot(x):
    """item-level bootstrap of the mean (as stats_analysis.boot_mean)"""
    x = np.asarray(x, float)
    return summ(x[np.random.default_rng(0).integers(0, len(x), (B, len(x)))].mean(1), x)


def cboot(x, g, strata=None):
    """cluster bootstrap: whole clusters g resampled with replacement (within each stratum if given);
    statistic = item-weighted mean of x over the resampled clusters"""
    x, g = np.asarray(x, float), np.asarray(g)
    labs, inv = np.unique(g, return_inverse=True)
    S, N = np.bincount(inv, weights=x), np.bincount(inv).astype(float)
    rng = np.random.default_rng(0)
    if strata is None:
        idx = rng.integers(0, len(labs), (B, len(labs)))
    else:
        st = pd.Series(np.asarray(strata)).groupby(inv).first().to_numpy()
        idx = np.hstack([np.flatnonzero(st == s)[rng.integers(0, int((st == s).sum()), (B, int((st == s).sum())))]
                         for s in pd.unique(st)])
    e = summ(S[idx].sum(1) / N[idx].sum(1), x)
    e["n_clusters"] = int(len(labs))
    return e


def sign_test(dlt):
    """exact two-sided sign test; zero differences dropped (as stats_analysis.pair_acc)"""
    dlt = np.asarray(dlt, float)
    pos, neg = int((dlt > 0).sum()), int((dlt < 0).sum())
    p = stats.binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0
    return {"pos": pos, "neg": neg, "zero": int((dlt == 0).sum()), "p": float(p)}


def wilcoxon_p(dlt):
    dlt = np.asarray(dlt, float)
    return float(stats.wilcoxon(dlt).pvalue) if np.any(dlt != 0) else 1.0


def icc1(x, g):
    """one-way ANOVA intraclass correlation of x within clusters g, and the adjusted mean cluster size n0"""
    x = np.asarray(x, float)
    labs, inv = np.unique(np.asarray(g), return_inverse=True)
    n_i = np.bincount(inv).astype(float)
    m_i = np.bincount(inv, weights=x) / n_i
    N, G = len(x), len(labs)
    msb = (n_i * (m_i - x.mean()) ** 2).sum() / (G - 1)
    msw = ((x - m_i[inv]) ** 2).sum() / (N - G)
    n0 = (N - (n_i ** 2).sum() / N) / (G - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw)), float(n0)


def query_level(num, dm, g):
    """per cluster: sign of the summed integer accuracy numerators (exact) and the mean margin difference.
    Exact sign test over clusters for accuracy, Wilcoxon over cluster means for margins."""
    gs = pd.Series(np.asarray(num)).groupby(np.asarray(g)).sum()
    gn = pd.Series(np.asarray(num)).groupby(np.asarray(g)).size()
    gm = pd.Series(np.asarray(dm, float)).groupby(np.asarray(g)).mean()
    st = sign_test(gs.to_numpy())
    return {"n_clusters": int(len(gs)), "acc_pos": st["pos"], "acc_neg": st["neg"], "acc_zero": st["zero"], "p_acc": st["p"],
            "lgt_pos": int((gm > 0).sum()), "lgt_neg": int((gm < 0).sum()), "p_lgt": wilcoxon_p(gm.to_numpy())}, gs, gn, gm


def width(e):
    return e["hi"] - e["lo"]


def fmt_ci(t, pct=True):
    p, lo, hi = t
    f = (lambda x: f"{100 * x:.0f}%") if pct else (lambda x: f"{x:.2f}")
    return f"{f(p)} [{f(lo)}, {f(hi)}]"


def fmt_d(e, pct=True):
    f = (lambda x: f"{100 * x:+.0f}") if pct else (lambda x: f"{x:+.2f}")
    return f"{f(e['mean'])} [{f(e['lo'])}, {f(e['hi'])}]"


def fmt_d3(t, pct=True):   # published (mean, lo, hi, p) lists
    return fmt_d({"mean": t[0], "lo": t[1], "hi": t[2]}, pct)


def fmt_p(p):
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


# ---------- F2 as published ----------
if not os.path.exists(os.path.join(sdir, "stats.json")):
    raise SystemExit(f"{sdir}/stats.json not found: run stats_analysis.py first (F2's published numbers are compared here)")
pub = json.load(open(os.path.join(sdir, "stats.json")))["heldout"]
sys.path.insert(0, BASE)
import rpm_gen as G  # noqa: E402  (the project's generator; no model involved)


# ---------- the progression space (generator only, no model) ----------
def v2_space():
    """Rebuild prog_succ.py's train / valid data as stats_eval.rebuild_v2 does (seed 1, K = 2, 120 / 80 / 120), and
    enumerate every progression query matrix gen_item can produce per d (as stats_analysis.prog_space).
    Returns {d: (space, train/valid queries, train/valid shots)}."""
    import random
    from itertools import permutations
    key = lambda m: tuple(map(tuple, m))
    rng = random.Random(1)

    def prog_matrix(d):
        while True:
            m = G.gen_matrix("progression", rng)
            if m[0][1] - m[0][0] == d:
                return m

    def prog_item(d):
        while True:
            it = G.make_item("progression", prog_matrix(d))
            if it is not None:
                return it

    res = {}
    for d in (-2, -1, 1, 2):
        q, s = set(), set()
        for split, m in (("train", 120), ("valid", 80), ("test", 120)):
            for _ in range(m):
                it = prog_item(d)
                shots = [prog_matrix(d) for _ in range(2)]
                for v in ("full", "corrupted", "zero"):
                    G.build_prompt(dict(it, d=d), shots, v, rng)
                if split != "test":
                    q.add(key(it["matrix"]))
                    s.update(key(x) for x in shots)
        sp = set()
        for ss in permutations([x for x in range(G.LO, G.HI + 1) if G.ok(x + 2 * d)], 3):
            m = [[x, x + d, x + 2 * d] for x in ss]
            if G.matrix_rules(m) == ["progression"] and G.matrix_rules(m[:2]) == ["progression"] \
                    and len({tuple(r) for r in m}) == 3 and G.make_item("progression", m) is not None:
                sp.add(key(m))
        res[f"{d:+d}"] = (sp, q, s)
    return res


SPACE = v2_space()

J = {"meta": {"inputs": "results/srvA_1108/Qwen2.5-<size>/stats_eval/items.csv.gz; stats/stats.json (F2 as published)",
              "alpha": ALPHA, "bootstrap_resamples": B, "bootstrap_seed": "numpy default_rng(0) per interval",
              "holm_family": "per model, the 8 tests of this file: a_strict_acc, a_strict_lgt, aq_all_acc, aq_all_lgt, "
                             "aq_strict_acc, aq_strict_lgt, b_query_acc, b_query_lgt",
              "notes": "acc differences are proportions (x100 = percentage points); margins in nats",
              # +k queries stats_eval.py can draw: q with q and q + k both in LO..HI
              "n_possible_kq": int(sum(len([x for x in range(G.LO, G.HI + 1) if G.ok(x + int(k))]) for k in DS_))},
     "models": {}}
checks = []
for name in SIZES:
    df = load_items(name)
    R = {}
    # ======================= (a) prog:<d> vs prog:pooled =======================
    # the held-out prog:<d> matrices (all of them, before the full-context filter) vs the generator's space
    sp_rows = {}
    for d in DS_:
        sp, used_q, used_s = SPACE[d]
        h = df[(df.task == "v2") & (df.target == f"prog:{d}") & (df.cond == "clean_full")]
        held = {tuple(tuple(int(c) for c in r) for r in m.split("|")) for m in h.matrix}
        rest = sp - used_q
        seen_flag = {tuple(tuple(int(c) for c in r) for r in m.split("|")): bool(f) for m, f in zip(h.matrix, h.seen_as_shot)}
        assert all(seen_flag[m] == (m in used_s) for m in held), "seen_as_shot != rebuilt train/valid shots"
        sp_rows[d] = {"space": len(sp), "used_as_query": len(used_q & sp), "remaining": len(rest), "held_out": len(held),
                      "held_out_is_all_remaining": held == rest, "held_out_seen_as_shot": int(sum(seen_flag.values())),
                      "query_rows_in_space": len({m[2][:2] for m in sp}), "query_rows_held_out": len({m[2][:2] for m in held})}
    R["space"] = sp_rows
    parts = []
    for d in DS_:
        C, M, S = item_table(df, "v2", f"prog:{d}", ALPHA)
        if not len(C):
            continue
        meta = df[(df.task == "v2") & (df.target == f"prog:{d}") & (df.cond == "none") & (df.alpha == ALPHA)].set_index("item")
        parts.append(pd.DataFrame({"d": d, "item": C.index.to_numpy(), "seen": S.reindex(C.index).to_numpy().astype(bool),
                                   "matrix": meta.matrix.reindex(C.index).to_numpy(), "answer": meta.answer.reindex(C.index).to_numpy(),
                                   "none": C["none"].to_numpy(), "own": C[f"prog:{d}"].to_numpy(), "pooled": C["prog:pooled"].to_numpy(),
                                   "m_own": M[f"prog:{d}"].to_numpy(), "m_pooled": M["prog:pooled"].to_numpy()}))
    P = pd.concat(parts, ignore_index=True)
    q_row = P.matrix.str.split("|").str[2]
    assert ((q_row.str[1].astype(int) - q_row.str[0].astype(int)) == P.d.astype(int)).all(), "d of the query row != target d"
    assert (q_row.str[2].astype(int) == P.answer).all(), "answer != third cell of the query row"
    P["qrow"] = P.d + ":" + q_row.str[:2]
    P["dacc"] = (P.own - P.pooled).round().astype(int)          # -1 / 0 / +1
    P["dlgt"] = P.m_own - P.m_pooled

    def comp_a(sub, tests=True):
        n = len(sub)
        e = {"n": n, "n_by_d": {d: int((sub.d == d).sum()) for d in DS_}, "n_query_rows": int(sub.qrow.nunique()),
             "none": wilson(int(sub.none.sum()), n), "own": wilson(int(sub.own.sum()), n), "pooled": wilson(int(sub.pooled.sum()), n),
             "acc_diff": boot(sub.dacc), "lgt_diff": boot(sub.dlgt),
             "acc_diff_cluster_qrow": cboot(sub.dacc, sub.qrow), "lgt_diff_cluster_qrow": cboot(sub.dlgt, sub.qrow),
             "by_d": {d: {"n": int((sub.d == d).sum()), "none": float(sub.none[sub.d == d].mean()), "own": float(sub.own[sub.d == d].mean()),
                          "pooled": float(sub.pooled[sub.d == d].mean())} for d in DS_ if (sub.d == d).any()}}
        st = sign_test(sub.dacc)
        e["only_own_correct"], e["only_pooled_correct"] = st["pos"], st["neg"]
        if tests:
            e["p_acc"], e["p_lgt"] = st["p"], wilcoxon_p(sub.dlgt)
        return e

    strict, seen = P[~P.seen], P[P.seen]
    A = {"all": comp_a(P), "strict": comp_a(strict), "seen_as_shot": comp_a(seen, tests=False)}
    # strict minus seen (difference in differences), independent bootstrap of the two subsets, descriptive
    r0, r1 = np.random.default_rng(0), np.random.default_rng(1)
    for key_, col in (("acc", "dacc"), ("lgt", "dlgt")):
        x1, x0 = strict[col].to_numpy(float), seen[col].to_numpy(float)
        bs = x1[r0.integers(0, len(x1), (B, len(x1)))].mean(1) - x0[r1.integers(0, len(x0), (B, len(x0)))].mean(1)
        A[f"strict_minus_seen_{key_}"] = summ(bs, [x1.mean() - x0.mean()])
    if pub:
        v = pub[name]["v2"]
        A["f2_published"] = {k_: v[k_] for k_ in ("n_prog_by_d", "none", "own", "pooled", "acc_own_vs_pooled", "lgt_own_vs_pooled",
                                                    "acc_own_vs_pooled_holm", "lgt_own_vs_pooled_holm")}
        a = A["all"]
        ok = (a["n_by_d"] == v["n_prog_by_d"] and np.isclose(a["none"][0], v["none"], rtol=1e-12) and np.isclose(a["own"][0], v["own"], rtol=1e-12)
              and np.isclose(a["pooled"][0], v["pooled"], rtol=1e-12)
              and np.isclose(a["acc_diff"]["mean"], v["acc_own_vs_pooled"][0], rtol=1e-12) and np.isclose(a["p_acc"], v["acc_own_vs_pooled"][3], rtol=1e-6)
              and np.isclose(a["lgt_diff"]["mean"], v["lgt_own_vs_pooled"][0], rtol=1e-9) and np.isclose(a["p_lgt"], v["lgt_own_vs_pooled"][3], rtol=1e-6))
        assert ok, f"{name}: recomputed (a) all-item numbers differ from F2"
        checks.append((name, "a", max(abs(a["acc_diff"]["lo"] - v["acc_own_vs_pooled"][1]), abs(a["acc_diff"]["hi"] - v["acc_own_vs_pooled"][2])),
                       max(abs(a["lgt_diff"]["lo"] - v["lgt_own_vs_pooled"][1]), abs(a["lgt_diff"]["hi"] - v["lgt_own_vs_pooled"][2]))))
    # (a') query-row level tests
    AQ = {}
    for lab, sub in (("all", P), ("strict", strict)):
        ql, gs, gn, gm = query_level(sub.dacc, sub.dlgt, sub.qrow)
        ql["min_query_acc"] = {"qrow": str((gs / gn).idxmin()), "diff": float((gs / gn).min()), "n": int(gn[(gs / gn).idxmin()])}
        ql["min_query_lgt"] = {"qrow": str(gm.idxmin()), "diff": float(gm.min())}
        ql["width_ratio_acc"] = width(A[lab]["acc_diff_cluster_qrow"]) / width(A[lab]["acc_diff"])
        ql["width_ratio_lgt"] = width(A[lab]["lgt_diff_cluster_qrow"]) / width(A[lab]["lgt_diff"])
        ql["deff_acc"] = (A[lab]["acc_diff_cluster_qrow"]["sd"] / A[lab]["acc_diff"]["sd"]) ** 2
        ql["deff_lgt"] = (A[lab]["lgt_diff_cluster_qrow"]["sd"] / A[lab]["lgt_diff"]["sd"]) ** 2
        ql["icc_acc"], ql["n0"] = icc1(sub.dacc, sub.qrow)
        ql["icc_lgt"], _ = icc1(sub.dlgt, sub.qrow)
        ql["per_query"] = [{"qrow": g_, "n": int(gn[g_]), "acc_diff": float(gs[g_] / gn[g_]), "lgt_diff": float(gm[g_])} for g_ in gs.index]
        AQ[lab] = ql
    R["a"], R["a_query_rows"] = A, AQ

    # ======================= (b) +k task: prog:<k> vs the other three prog:<d'> =======================
    parts, gen = [], {}
    for k in DS_:
        C, M, _ = item_table(df, "v2", f"plus:{k}", ALPHA)
        gen[k] = int(df[(df.task == "v2") & (df.target == f"plus:{k}") & (df.cond == "clean_full")].item.nunique())
        o = [f"prog:{j}" for j in DS_ if j != k]
        meta = df[(df.task == "v2") & (df.target == f"plus:{k}") & (df.cond == "none") & (df.alpha == ALPHA)].set_index("item").reindex(C.index)
        q = meta.matrix.str[0].astype(int)
        assert ((meta.matrix.str[1].astype(int) == meta.answer) & (q + int(k) == meta.answer)).all(), "+k item: matrix != [q, q+k]"
        parts.append(pd.DataFrame({"k": k, "item": C.index.to_numpy(), "q": q.to_numpy(), "same": C[f"prog:{k}"].to_numpy(),
                                   "diff": C[o].mean(axis=1).to_numpy(), "num3": (3 * C[f"prog:{k}"] - C[o].sum(axis=1)).round().astype(int).to_numpy(),
                                   "m_same": M[f"prog:{k}"].to_numpy(), "m_diff": M[o].mean(axis=1).to_numpy()}))
    K = pd.concat(parts, ignore_index=True)
    K["kq"] = K.k + ":" + K.q.astype(str)
    K["dacc"], K["dlgt"] = K.same - K["diff"], K.m_same - K.m_diff
    sizes = K.groupby("kq").size()
    Bk = {"n_generated": int(sum(gen.values())), "n_generated_by_k": gen, "n_used": int(len(K)),
          "n_used_by_k": {k: int((K.k == k).sum()) for k in DS_}, "n_kq": int(K.kq.nunique()),
          "n_q_by_k": {k: int(K[K.k == k].q.nunique()) for k in DS_},
          "q_values_by_k": {k: sorted(int(x) for x in K[K.k == k].q.unique()) for k in DS_},
          "cluster_size": {"min": int(sizes.min()), "median": float(sizes.median()), "max": int(sizes.max())},
          "same": float(K.same.mean()), "diff": float(K["diff"].mean())}
    for lab, col in (("acc", "dacc"), ("lgt", "dlgt")):
        it, cl, cs = boot(K[col]), cboot(K[col], K.kq), cboot(K[col], K.kq, strata=K.k)
        icc, n0 = icc1(K[col], K.kq)
        deff = (cl["sd"] / it["sd"]) ** 2
        Bk[lab] = {"item": it, "cluster_kq": cl, "cluster_kq_strat_k": cs, "icc": icc, "n0": n0, "deff": deff,
                   "deff_strat_k": (cs["sd"] / it["sd"]) ** 2, "n_eff": len(K) / deff, "width_ratio": width(cl) / width(it)}
    st = sign_test(K.dacc)
    Bk["acc"]["p_item"], Bk["acc"]["item_pos"], Bk["acc"]["item_neg"] = st["p"], st["pos"], st["neg"]
    Bk["lgt"]["p_item"] = wilcoxon_p(K.dlgt)
    ql, gs, gn, gm = query_level(K.num3, K.dlgt, K.kq)
    ga = gs / (3 * gn)
    ql["min_query_acc"] = {"kq": str(ga.idxmin()), "diff": float(ga.min()), "n": int(gn[ga.idxmin()])}
    ql["min_query_lgt"] = {"kq": str(gm.idxmin()), "diff": float(gm.min())}
    ql["per_query"] = [{"kq": g_, "n": int(gn[g_]), "same": float(K.same[K.kq == g_].mean()), "diff": float(K["diff"][K.kq == g_].mean()),
                        "acc_diff": float(ga[g_]), "lgt_diff": float(gm[g_])} for g_ in gs.index]
    Bk["query_level"] = ql
    if pub:
        v = pub[name]["v2"]
        Bk["f2_published"] = {k_: v[k_] for k_ in ("n_plus_by_k", "same", "diff", "acc_same_vs_diff", "lgt_same_vs_diff",
                                                     "acc_same_vs_diff_holm", "lgt_same_vs_diff_holm")}
        ok = (Bk["n_used_by_k"] == v["n_plus_by_k"] and np.isclose(Bk["same"], v["same"], rtol=1e-12) and np.isclose(Bk["diff"], v["diff"], rtol=1e-12)
              and np.isclose(Bk["acc"]["item"]["mean"], v["acc_same_vs_diff"][0], rtol=1e-12) and np.isclose(Bk["acc"]["p_item"], v["acc_same_vs_diff"][3], rtol=1e-6)
              and np.isclose(Bk["lgt"]["item"]["mean"], v["lgt_same_vs_diff"][0], rtol=1e-9) and np.isclose(Bk["lgt"]["p_item"], v["lgt_same_vs_diff"][3], rtol=1e-6))
        assert ok, f"{name}: recomputed (b) item-level numbers differ from F2"
        checks.append((name, "b", max(abs(Bk["acc"]["item"]["lo"] - v["acc_same_vs_diff"][1]), abs(Bk["acc"]["item"]["hi"] - v["acc_same_vs_diff"][2])),
                       max(abs(Bk["lgt"]["item"]["lo"] - v["lgt_same_vs_diff"][1]), abs(Bk["lgt"]["item"]["hi"] - v["lgt_same_vs_diff"][2]))))
        for lab, key_ in (("acc", "acc_same_vs_diff"), ("lgt", "lgt_same_vs_diff")):
            Bk[lab]["width_ratio_vs_published"] = width(Bk[lab]["cluster_kq"]) / (v[key_][2] - v[key_][1])
    R["b"] = Bk

    # ======================= Holm within model, 8 tests =======================
    fam = {"a_strict_acc": A["strict"]["p_acc"], "a_strict_lgt": A["strict"]["p_lgt"],
           "aq_all_acc": AQ["all"]["p_acc"], "aq_all_lgt": AQ["all"]["p_lgt"],
           "aq_strict_acc": AQ["strict"]["p_acc"], "aq_strict_lgt": AQ["strict"]["p_lgt"],
           "b_query_acc": ql["p_acc"], "b_query_lgt": ql["p_lgt"]}
    R["holm"] = dict(zip(fam, map(float, holm(list(fam.values())))))
    R["p_unadjusted"] = fam
    J["models"][name] = R
    print(f"{name}: (a) all n={A['all']['n']} strict n={A['strict']['n']} seen n={A['seen_as_shot']['n']}; "
          f"(b) {Bk['n_used']}/{Bk['n_generated']} prompts, {Bk['n_kq']} (k,q) pairs", flush=True)

J["meta"]["max_abs_ci_endpoint_diff_vs_published_F2"] = {f"{n}_{s}": {"acc": a, "lgt": l} for n, s, a, l in checks}

# =========================================== markdown ===========================================
M_ = J["models"]
V = lambda f: [f(M_[s]) for s in SIZES]
pp = lambda x: 100 * x


def span(vals, fm="{:.0f}", sep="–"):
    lo, hi = fm.format(min(vals)), fm.format(max(vals))
    return lo if lo == hi else f"{lo}{sep}{hi}"


def sspan(vals, fm="{:+.0f}"):            # signed values: "+25 到 +50"
    return span(vals, fm, " 到 ")


def mag(p):                                # order of magnitude of a tiny p value
    return f"1e-{-int(np.floor(np.log10(p)))}"


st_ = lambda m: m["a"]["strict"]
ql_ = lambda m: m["b"]["query_level"]
nbd = st_(M_[SIZES[0]])["n_by_d"]
nbd_txt = " / ".join(str(nbd[d]) for d in DS_) if all(st_(M_[s])["n_by_d"] == nbd for s in SIZES) else "各规模不同，见 (a) 表"
did_in = [s for s in SIZES if M_[s]["a"]["strict_minus_seen_acc"]["lo"] <= 0 <= M_[s]["a"]["strict_minus_seen_acc"]["hi"]]
G_kq = M_[SIZES[0]]["b"]["n_kq"]
full_q = [s for s in SIZES if ql_(M_[s])["acc_pos"] == ql_(M_[s])["n_clusters"]]
part_q = [s for s in SIZES if s not in full_q]


def worst_kq(s):
    w = ql_(M_[s])["min_query_acc"]
    lg = next(x["lgt_diff"] for x in ql_(M_[s])["per_query"] if x["kq"] == w["kq"])
    k_, q_ = w["kq"].split(":")
    return f"k={k_}、q={q_} 上 {pp(w['diff']):+.0f} 个百分点，这个查询的 logit 差 {lg:+.2f}"


q_txt = "；".join(([f"{'、'.join(full_q)} 的 {G_kq} 个 (k, q) 全部是 k 相同更好"] if full_q else [])
                 + [f"{s} 是 {ql_(M_[s])['acc_pos']} / {ql_(M_[s])['n_clusters']}（{worst_kq(s)}）" for s in part_q])
lgt_all = all(ql_(M_[s])["lgt_pos"] == ql_(M_[s])["n_clusters"] for s in SIZES)
lgt_txt = (f"在四个规模上都是 {G_kq} / {G_kq} 为正" if lgt_all else "为正的个数 " + "、".join(f"{s} {ql_(M_[s])['lgt_pos']} / {ql_(M_[s])['n_clusters']}" for s in SIZES))
md = []
md.append("# 留出重测 v2 的稳健性：更严子集、+k 任务按查询聚类（P7 heldout_v2_strict）\n")
md.append(
    f"- (a) 严子集（去掉在 v2 提取提示里当过示例矩阵的题）每个规模 {span(V(lambda m: st_(m)['n']))} 题（d = −2 / −1 / +1 / +2：{nbd_txt}，"
    f"{span(V(lambda m: st_(m)['n_query_rows']))} 个查询行）。同 d 的 v_prog 比混合 d 的高 "
    + "、".join(f"{s} {fmt_d(st_(M_[s])['acc_diff'])}" for s in SIZES)
    + f" 个百分点，Holm 后 p ≤ {fmt_p(max(V(lambda m: m['holm']['a_strict_acc'])))}；logit 差 {sspan(V(lambda m: st_(m)['lgt_diff']['mean']), '{:+.2f}')}"
    f"（Holm 后 p ≤ {fmt_p(max(V(lambda m: m['holm']['a_strict_lgt'])))}）。F2 全部题是 {sspan([pp(pub[s]['v2']['acc_own_vs_pooled'][0]) for s in SIZES])} 个百分点、"
    f"logit {sspan([pub[s]['v2']['lgt_own_vs_pooled'][0] for s in SIZES], '{:+.2f}')}；"
    + (f"严子集减当过示例的补集，四个规模的区间都含 0。\n" if len(did_in) == len(SIZES) else f"严子集减补集的区间含 0 的有 {'、'.join(did_in) or '无'}。\n")
    + f"- (b) +k 任务每个规模 {span(V(lambda m: m['b']['n_used']))} 个提示（生成 {span(V(lambda m: m['b']['n_generated']))}），只有 {span(V(lambda m: m['b']['n_kq']))} 个不同的 (k, q)，"
    f"k=±1 / ±2 而且答案是一位数的查询总共就这 {J['meta']['n_possible_kq']} 个；每个 (k, q) 有 {min(V(lambda m: m['b']['cluster_size']['min']))}–{max(V(lambda m: m['b']['cluster_size']['max']))} 个提示。"
    f"按 (k, q) 聚类 bootstrap，点估计不变，准确率差的区间是 F2 逐题区间的 {span(V(lambda m: m['b']['acc']['width_ratio_vs_published']), '{:.1f}')} 倍宽"
    f"（设计效应 {span(V(lambda m: m['b']['acc']['deff']), '{:.1f}')}，相当于 {span(V(lambda m: m['b']['acc']['n_eff']))} 个独立提示），"
    f"logit 差 {span(V(lambda m: m['b']['lgt']['width_ratio_vs_published']), '{:.1f}')} 倍（设计效应 {span(V(lambda m: m['b']['lgt']['deff']), '{:.1f}')}）；"
    f"聚类区间下限仍有 {sspan(V(lambda m: pp(m['b']['acc']['cluster_kq']['lo'])))} 个百分点。\n"
    f"- 查询级：{q_txt}，精确符号检验 p ≤ {fmt_p(max(V(lambda m: ql_(m)['p_acc'])))}（Holm 后 ≤ {fmt_p(max(V(lambda m: m['holm']['b_query_acc'])))}）；"
    f"logit 差{lgt_txt}（Wilcoxon p ≤ {fmt_p(max(V(lambda m: ql_(m)['p_lgt'])))}）。F2 的逐题 p 是 {mag(min(pub[s]['v2']['acc_same_vs_diff'][3] for s in SIZES))} 到 {mag(max(pub[s]['v2']['acc_same_vs_diff'][3] for s in SIZES))}。\n"
    f"- 结论：F2 的逐题区间回答“同一个生成器再抽一批提示”（q 逐个提示独立抽，{G_kq} 个查询都在），这个问题上它是对的；"
    f"要说效应对各个查询都成立，准确率差的区间要宽 {span(V(lambda m: m['b']['acc']['width_ratio_vs_published']), '{:.1f}')} 倍、"
    f"logit 差 {span(V(lambda m: m['b']['lgt']['width_ratio_vs_published']), '{:.1f}')} 倍，p 要用查询级的，结论不变。"
    f"progression 那一半按查询行聚类（a′）区间宽 {span(V(lambda m: m['a_query_rows']['all']['width_ratio_acc']), '{:.1f}')} 倍"
    f"（logit 差 {span(V(lambda m: m['a_query_rows']['all']['width_ratio_lgt']), '{:.1f}')} 倍），查询行级 Holm 后 p ≤ "
    f"{fmt_p(max(V(lambda m: max(m['holm']['aq_all_acc'], m['holm']['aq_all_lgt']))))}。\n")
md.append("脚本 `p7/heldout_v2_strict.py`，只读 `results/srvA_1108/Qwen2.5-<规模>/stats_eval/items.csv.gz` 和 `stats/stats.json`（F2 已发表的数），"
          "数值在同目录的 `heldout_v2_strict.json`。定义同 `stats_analysis.py` 的 F 节：只用完整上下文答对的题；答对 = top-1 是答案数字；"
          "logit 差 = 答案数字的 log 概率减去其余 9 个数字里最大的（nats）。准确率差用逐题的精确符号检验（0/1 配对时就是精确 McNemar），"
          "logit 差用 Wilcoxon 符号秩检验，区间是 bootstrap 2000 次的 2.5 / 97.5 分位，每个区间单独用 `default_rng(0)`。"
          "本文件重算的 F2 全部题数字（点估计和 p）和 `stats.json` 逐位一致（脚本里有断言），区间端点和已发表的差在 "
          f"{100 * max(a for _, _, a, _ in checks):.1f} 个百分点 / {max(l for *_, l in checks):.2f} nats 以内（bootstrap 抽样误差）。"
          "Holm：每个模型内部，本文件的 8 个检验一起校正（(a) 严子集的准确率、logit 差；(a′) 全部题和严子集按查询行的准确率、logit 差；"
          "(b) 按 (k, q) 的准确率、logit 差）。F2 行的 Holm p 是 F2 自己那 16 个检验的。“当过示例”的子集只给区间，不做检验。\n")

# ---- (a)
md.append("## (a) 按 d 的 v_prog vs 混合 d 的 v_prog（α=3）：去掉当过示例矩阵的题\n")
SP = M_[SIZES[0]]["space"]
all_rest = all(M_[s]["space"][d]["held_out_is_all_remaining"] for s in SIZES for d in DS_)
md.append(f"{sum(SP[d]['held_out'] for d in DS_)} 道留出 progression 矩阵"
          + ("在四个规模上是同一批，就是生成器能出的矩阵里去掉 `prog_succ.py` train / valid 查询矩阵以后剩下的全部（脚本里按种子重建、枚举核对过）："
             if all_rest else "（不是生成器剩下的全部，见 json 的 space）：")
          + "d = −2 / −1 / +1 / +2 各 " + " / ".join(str(SP[d]["held_out"]) for d in DS_)
          + " 个（生成器一共 " + " / ".join(str(SP[d]["space"]) for d in DS_) + " 个，train / valid 用掉 " + " / ".join(str(SP[d]["used_as_query"]) for d in DS_) + " 个）。"
          f"其中 {sum(SP[d]['held_out_seen_as_shot'] for d in DS_)} 个在 train / valid 的提示里当过示例矩阵（`seen_as_shot`，和按种子重建的示例逐个核对一致），"
          f"严子集剩 {sum(SP[d]['held_out'] - SP[d]['held_out_seen_as_shot'] for d in DS_)} 个，全是 d=±1；"
          "完整上下文答错的题照 F2 去掉，所以 n 可能少一两题。“只有同 d 对 / 只有混合对”是两边结果不一致的题数（符号检验用的就是这两个数）。\n")
md.append("| 规模 | 题集 | n（d = −2 / −1 / +1 / +2） | 不注入 | 同 d 的 v_prog | 混合 d 的 v_prog | 准确率差（百分点）[95% 区间] | 只有同 d 对 / 只有混合对 | p | p（Holm） | logit 差 [95% 区间] | p | p（Holm） |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for s in SIZES:
    A, H = M_[s]["a"], M_[s]["holm"]
    if "f2_published" in A:
        v = A["f2_published"]
        nb = v["n_prog_by_d"]
        md.append(f"| {s} | F2 已发表（全部题） | {sum(nb.values())}（{' / '.join(str(nb[d]) for d in DS_)}） | {100 * v['none']:.0f}% | {100 * v['own']:.0f}% | {100 * v['pooled']:.0f}% | "
                  f"{fmt_d3(v['acc_own_vs_pooled'])} | | {fmt_p(v['acc_own_vs_pooled'][3])} | {fmt_p(v['acc_own_vs_pooled_holm'])}（F2） | "
                  f"{fmt_d3(v['lgt_own_vs_pooled'], False)} | {fmt_p(v['lgt_own_vs_pooled'][3])} | {fmt_p(v['lgt_own_vs_pooled_holm'])}（F2） |")
    for lab, nm in (("all", "全部题（本文件重算）"), ("strict", "严子集：没当过示例"), ("seen_as_shot", "当过示例的（补集）")):
        e = A[lab]
        nb = e["n_by_d"]
        ptxt = (f"{fmt_p(e['p_acc'])} | {fmt_p(H['a_strict_acc']) if lab == 'strict' else '—'} | {fmt_d(e['lgt_diff'], False)} | {fmt_p(e['p_lgt'])} | "
                f"{fmt_p(H['a_strict_lgt']) if lab == 'strict' else '—'}") if "p_acc" in e else f"— | — | {fmt_d(e['lgt_diff'], False)} | — | —"
        md.append(f"| {s} | {nm} | {e['n']}（{' / '.join(str(nb[d]) for d in DS_)}） | {fmt_ci(e['none'])} | {fmt_ci(e['own'])} | {fmt_ci(e['pooled'])} | "
                  f"{fmt_d(e['acc_diff'])} | {e['only_own_correct']} / {e['only_pooled_correct']} | {ptxt} |")
md.append("")
md.append("严子集按 d 拆开，以及严子集减补集（两个子集各自 bootstrap，只作描述）：\n")
md.append("| 规模 | d=−1：n | 不注入 / 同 d / 混合 d | d=+1：n | 不注入 / 同 d / 混合 d | 严子集 − 补集：准确率差（百分点） | logit 差 |")
md.append("|---|---|---|---|---|---|---|")
for s in SIZES:
    A = M_[s]["a"]
    bd = A["strict"]["by_d"]
    cell = lambda d: f"{bd[d]['n']} | {100 * bd[d]['none']:.0f}% / {100 * bd[d]['own']:.0f}% / {100 * bd[d]['pooled']:.0f}%"
    md.append(f"| {s} | {cell('-1')} | {cell('+1')} | {fmt_d(A['strict_minus_seen_acc'])} | {fmt_d(A['strict_minus_seen_lgt'], False)} |")
md.append("")

# ---- (a')
md.append("## (a′) 补充：同一个比较按查询行聚类\n")
md.append(f"本节是任务之外的补充：F2 左半边也有同样的聚类问题。progression 题的答案只由查询行 (q0, q1) 决定，"
          f"{sum(SP[d]['held_out'] for d in DS_)} 道留出题只有 {M_[SIZES[0]]['a_query_rows']['all']['n_clusters']} 个不同的查询行"
          "（d = −2 / −1 / +1 / +2：" + " / ".join(str(SP[d]["query_rows_held_out"]) for d in DS_)
          + "；生成器里一共 " + " / ".join(str(SP[d]["query_rows_in_space"]) for d in DS_) + " 个），"
          f"严子集 {M_[SIZES[0]]['a']['strict']['n']} 题有 {M_[SIZES[0]]['a_query_rows']['strict']['n_clusters']} 个。"
          "这里把同一个查询行的题当一簇：区间是整簇有放回重抽（按题数加权的均值），"
          "查询行级的检验是对每个查询行的平均差做符号检验（准确率）和 Wilcoxon（logit 差）。宽度比 = 聚类区间宽度 / 逐题区间宽度（本文件重算的逐题区间）。\n")
md.append("| 规模 | 题集 | n | 查询行 | 准确率差：逐题区间 | 按查询行聚类 | 宽度比 | 查询行级 正 / 负 / 平 | p | p（Holm） | logit 差：逐题区间 | 按查询行聚类 | 宽度比 | 正 / 负 | p | p（Holm） |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for s in SIZES:
    A, AQ, H = M_[s]["a"], M_[s]["a_query_rows"], M_[s]["holm"]
    for lab, nm in (("all", "全部题"), ("strict", "严子集")):
        e, q = A[lab], AQ[lab]
        md.append(f"| {s} | {nm} | {e['n']} | {q['n_clusters']} | {fmt_d(e['acc_diff'])} | {fmt_d(e['acc_diff_cluster_qrow'])} | {q['width_ratio_acc']:.1f} | "
                  f"{q['acc_pos']} / {q['acc_neg']} / {q['acc_zero']} | {fmt_p(q['p_acc'])} | {fmt_p(H[f'aq_{lab}_acc'])} | "
                  f"{fmt_d(e['lgt_diff'], False)} | {fmt_d(e['lgt_diff_cluster_qrow'], False)} | {q['width_ratio_lgt']:.1f} | {q['lgt_pos']} / {q['lgt_neg']} | "
                  f"{fmt_p(q['p_lgt'])} | {fmt_p(H[f'aq_{lab}_lgt'])} |")
md.append("")
md.append("最差的查询行（全部题）：" + "；".join(
    f"{s} 准确率差最小 {100 * M_[s]['a_query_rows']['all']['min_query_acc']['diff']:+.0f}（{M_[s]['a_query_rows']['all']['min_query_acc']['qrow']}，"
    f"{M_[s]['a_query_rows']['all']['min_query_acc']['n']} 题），logit 差最小 {M_[s]['a_query_rows']['all']['min_query_lgt']['diff']:+.2f}"
    f"（{M_[s]['a_query_rows']['all']['min_query_lgt']['qrow']}）" for s in SIZES) + "。查询行写成 d:q0q1。\n")

# ---- (b)
md.append("## (b) +k 任务：v_prog,d 注入 k 相同 vs k 不同（α=3），按 (k, q) 聚类\n")
md.append("`stats_eval.py` 每个 k 生成 120 个提示：从答案仍是一位数的 x（k=±1 有 8 个，k=±2 有 7 个）里无放回抽 7 个，"
          "前 6 个做上文行 [x] [x+k]（标签打乱到没有一行满足 x+k），最后一个是查询 q。所以 q 在这 8 / 7 个值里均匀地逐个提示独立抽，"
          "k=±2 时 6 个上文行的 x 就是除 q 以外的全部取值，同一个 (k, q) 的提示只差行的顺序和打乱的标签；k=±1 时还差少掉的是哪个 x。"
          "比较和 F2 一样：每个提示上“k 相同的 v_prog,d”减“另外三个 v_prog,d 的平均”。\n")
md.append("| 规模 | 生成的提示 | 用到的提示（k = −2 / −1 / +1 / +2） | 不同的 (k, q)（每个 k 的 q 数） | 每个 (k, q) 的提示数 最少 / 中位 / 最多 | 簇内相关 ICC：准确率差 / logit 差 |")
md.append("|---|---|---|---|---|---|")
for s in SIZES:
    b = M_[s]["b"]
    md.append(f"| {s} | {b['n_generated']} | {b['n_used']}（{' / '.join(str(b['n_used_by_k'][k]) for k in DS_)}） | {b['n_kq']}（{' / '.join(str(b['n_q_by_k'][k]) for k in DS_)}） | "
              f"{b['cluster_size']['min']} / {b['cluster_size']['median']:.0f} / {b['cluster_size']['max']} | {b['acc']['icc']:.2f} / {b['lgt']['icc']:.2f} |")
md.append("")
md.append("宽度比 = 按 (k, q) 聚类的区间宽度 / F2 已发表的逐题区间宽度。设计效应 = (聚类 bootstrap 标准差 / 逐题 bootstrap 标准差)²，"
          "有效 n = 用到的提示数 / 设计效应。“按 k 分层”是每个 k 内部重抽 (k, q)（对应每个 k 固定 120 个提示的设计），作敏感性检查。"
          "查询级：每个 (k, q) 上 k 相同减 k 不同的平均差，正 / 负 / 平的个数，精确符号检验。\n")
md.append("准确率（百分点）：\n")
md.append("| 规模 | k 相同 / k 不同 | 差 | 逐题区间（F2 已发表） | F2 逐题 p | 按 (k, q) 聚类 | 按 k 分层聚类 | 宽度比 | 设计效应 | 有效 n | 查询级 正 / 负 / 平 | p | p（Holm） | 最差的 (k, q) |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for s in SIZES:
    b, H = M_[s]["b"], M_[s]["holm"]
    v, ql, a = b["f2_published"], b["query_level"], b["acc"]
    md.append(f"| {s} | {100 * b['same']:.0f}% / {100 * b['diff']:.0f}% | {100 * a['item']['mean']:+.1f} | {fmt_d3(v['acc_same_vs_diff'])} | {fmt_p(v['acc_same_vs_diff'][3])} | "
              f"{fmt_d(a['cluster_kq'])} | {fmt_d(a['cluster_kq_strat_k'])} | {a['width_ratio_vs_published']:.1f} | {a['deff']:.1f} | {a['n_eff']:.0f} | "
              f"{ql['acc_pos']} / {ql['acc_neg']} / {ql['acc_zero']} | {fmt_p(ql['p_acc'])} | {fmt_p(H['b_query_acc'])} | "
              f"k={ql['min_query_acc']['kq'].split(':')[0]}, q={ql['min_query_acc']['kq'].split(':')[1]}：{100 * ql['min_query_acc']['diff']:+.0f}（{ql['min_query_acc']['n']} 个提示） |")
md.append("")
md.append("logit 差（nats）：\n")
md.append("| 规模 | 差 | 逐题区间（F2 已发表） | F2 逐题 p | 按 (k, q) 聚类 | 按 k 分层聚类 | 宽度比 | 设计效应 | 有效 n | 查询级 正 / 负 | Wilcoxon p | p（Holm） | 最差的 (k, q) |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for s in SIZES:
    b, H = M_[s]["b"], M_[s]["holm"]
    v, ql, a = b["f2_published"], b["query_level"], b["lgt"]
    md.append(f"| {s} | {a['item']['mean']:+.2f} | {fmt_d3(v['lgt_same_vs_diff'], False)} | {fmt_p(v['lgt_same_vs_diff'][3])} | "
              f"{fmt_d(a['cluster_kq'], False)} | {fmt_d(a['cluster_kq_strat_k'], False)} | {a['width_ratio_vs_published']:.1f} | {a['deff']:.1f} | {a['n_eff']:.0f} | "
              f"{ql['lgt_pos']} / {ql['lgt_neg']} | {fmt_p(ql['p_lgt'])} | {fmt_p(H['b_query_lgt'])} | "
              f"k={ql['min_query_lgt']['kq'].split(':')[0]}, q={ql['min_query_lgt']['kq'].split(':')[1]}：{ql['min_query_lgt']['diff']:+.2f} |")
md.append("")

# ---- verdict
AQa = lambda m: m["a_query_rows"]["all"]
AQs = lambda m: m["a_query_rows"]["strict"]
md.append("## F2 的逐题区间是不是太窄\n")
md.append(
    f"- 逐题 bootstrap 和逐题检验把每个提示当成独立样本。+k 任务里每个提示的 q 都是独立均匀抽的，{G_kq} 个可能的查询都出现了，"
    f"所以 F2 的区间回答的是“从同一个生成器再抽一批 472–478 个提示，平均差落在哪里”，这个问题上它是对的。\n"
    f"- 同一个 (k, q) 的提示结果相关：准确率差的组内相关 ICC {span(V(lambda m: m['b']['acc']['icc']), '{:.2f}')}，logit 差 {span(V(lambda m: m['b']['lgt']['icc']), '{:.2f}')}，"
    f"平均每个查询约 {span(V(lambda m: m['b']['acc']['n0']))} 个提示。要说效应对不同的查询都成立，单位是查询："
    f"按 (k, q) 聚类后准确率差的区间宽 {span(V(lambda m: m['b']['acc']['width_ratio_vs_published']), '{:.1f}')} 倍"
    f"（3B / 7B / 14B / 32B：{' / '.join(f'{x:.1f}' for x in V(lambda m: m['b']['acc']['width_ratio_vs_published']))}；"
    f"设计效应 {span(V(lambda m: m['b']['acc']['deff']), '{:.1f}')}，相当于 {span(V(lambda m: m['b']['acc']['n_eff']))} 个独立提示），"
    f"logit 差宽 {span(V(lambda m: m['b']['lgt']['width_ratio_vs_published']), '{:.1f}')} 倍（设计效应 {span(V(lambda m: m['b']['lgt']['deff']), '{:.1f}')}）。"
    f"每个 k 内部重抽（对应每个 k 固定 120 个提示的设计）时设计效应小一些：准确率 {span(V(lambda m: m['b']['acc']['deff_strat_k']), '{:.1f}')}，"
    f"logit 差 {span(V(lambda m: m['b']['lgt']['deff_strat_k']), '{:.1f}')}。\n"
    f"- 两种算法下结论相同：聚类区间下限 {sspan(V(lambda m: pp(m['b']['acc']['cluster_kq']['lo'])))} 个百分点、logit 差 "
    f"{sspan(V(lambda m: m['b']['lgt']['cluster_kq']['lo']), '{:+.2f}')}；查询级 {q_txt}，p ≤ {fmt_p(max(V(lambda m: ql_(m)['p_acc'])))}。"
    f"F2 的逐题 p（{mag(min(pub[s]['v2']['acc_same_vs_diff'][3] for s in SIZES))} 到 {mag(max(pub[s]['v2']['acc_same_vs_diff'][3] for s in SIZES))}）"
    f"是按 472–478 个独立样本算的，报告里改用查询级的 p。\n"
    f"- progression 那一半（a′）：全部题按查询行聚类，准确率差的区间宽 {span(V(lambda m: AQa(m)['width_ratio_acc']), '{:.1f}')} 倍、"
    f"logit 差 {span(V(lambda m: AQa(m)['width_ratio_lgt']), '{:.1f}')} 倍；查询行级准确率为正的 {span(V(lambda m: AQa(m)['acc_pos']))} 个、"
    f"为负的最多 {max(V(lambda m: AQa(m)['acc_neg']))} 个（共 {AQa(M_[SIZES[0]])['n_clusters']} 个查询行，其余持平），Holm 后 p ≤ "
    f"{fmt_p(max(V(lambda m: max(m['holm']['aq_all_acc'], m['holm']['aq_all_lgt']))))}。"
    f"严子集每个查询行平均约 {span(V(lambda m: AQs(m)['n0']), '{:.1f}')} 题，聚类和逐题区间差不多（宽度比 {span(V(lambda m: AQs(m)['width_ratio_acc']), '{:.1f}')}），"
    f"聚类区间是 " + "、".join(f"{s} {fmt_d(st_(M_[s])['acc_diff_cluster_qrow'])}" for s in SIZES) + "。\n")

open(os.path.join(out, "heldout_v2_strict.md"), "w").write("\n".join(md) + "\n")


def conv(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


json.dump(J, open(os.path.join(out, "heldout_v2_strict.json"), "w"), indent=1, default=conv, ensure_ascii=False)
print(open(os.path.join(out, "heldout_v2_strict.md")).read())
