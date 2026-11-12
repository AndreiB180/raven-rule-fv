"""P7 cue_split (11/09): do the held-out results (stats_tables.md F1, F2) and the rule transplant (table A) depend on
cue rows?
  python -I -B p7/cue_split.py [results dir] [out dir] [cue_flags.csv]    (run in 02_rpm_rule_fv/)
  python -I -B p7/cue_split.py --md-only [out dir]    rewrites cue_split.md from cue_split.json (standard library only)
Defaults: ../results, ../stats/p7, <out dir>/cue_flags.csv; ../stats/stats.json is read for the self-check.
No model and no GPU: every number comes from per-item files already on disk.

Cue row (p7/cue_flags.py, stats/p7/cue_flags.md). rpm_gen.build_prompt's corrupted variant keeps the first two cells of
every context row and shuffles the third cells across all of them until no row obeys the rule. A context row whose first
two cells equal the query row's (q0, q1) then shows a wrong third cell right next to the query's own pattern, and the
model tends to copy it (P1 re-split review). Flags per item come from cue_flags.csv (replayed from the original seeds and
checked against the saved data there): has_cue_row for matrix items; for +k items (demonstrations [x] [x+k], query [q] [)
has_cue_x, a demonstration with x = q, which never occurs (rng.sample draws q and the six x without replacement). In the
rule transplant the flag belongs to the K=2 prompts (corrupted and full_K2 share their shots); full_K0 has no shots and no
cue row. The flags and cue values are re-derived here from the CSV's context_intact / labels_corrupted columns (STOP if
they disagree).

Definitions and tests as stats_analysis.py section F and table A:
  items    only items the model solves in full context (full_correct), as F1 / F2
  correct  top-1 token is the answer digit; margin = log P(answer) - max log P(other digit), nats
  F1       corrupted v1 prompts, alpha 1, rules constant / distribute_three / progression (mixed-d vector): own vector vs the
           best other vector (other rules' vectors and ctrl:mean_of_rules, not copy), chosen on all items as in F1 and kept
           for the subsets (re-chosen within each subset as a sensitivity check); own vs the mean of the three random-head
           vectors; no-vector accuracy
  F2       v2 progression items (same-d shots, four d pooled): prog:d vs prog:pooled at alpha 3 (as F2) and alpha 1;
           +k items: prog:k vs the mean of the three other prog:d (k = d vs k != d), split by has_cue_x
  table A  the six paired comparisons of table A (exact McNemar), split by the cue flag of the K=2 prompts
  copy     on cue items whose cue row shows a wrong value: how often the top-1 is that value; baseline: how often the
           top-1 equals the third cell of one of the item's other context rows (average over its other rows whose
           corrupted third cell is neither the answer nor a cue value; transplant: nor a+3d)
  tests    exact sign test of per-item accuracy differences (= exact McNemar for 0/1 pairs); Wilcoxon signed-rank of margin
           differences; bootstrap 95% intervals over items (2000 resamples, seed 0 for every comparison); Holm within each
           model and subset over F's 16 tests (the cue subset has no +k item, so 14) and over table A's 6 tests. Cue vs
           no-cue (two independent groups of items): difference of the group means, bootstrap interval resampling within
           each group, two-sided permutation p (10000 relabellings), as stats_prog_resplit.py. F2 at alpha 1, the
           re-chosen comparators and every cue vs no-cue difference are uncorrected.
Self-check: on all items the script must reproduce stats/stats.json (F1, F2: n, every point estimate, raw and Holm p;
table A: both rates, discordant counts, raw and Holm p), else STOP. Bootstrap intervals differ from stats_tables.md only
through the resampling draws (stats_analysis.py runs one generator through all sections); the largest difference is
reported.
"""
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SIZES = ["3B", "7B", "14B", "32B"]
TDIR = {"3B": "v2_transplant", "7B": os.path.join("Qwen2.5-7B", "v2_transplant"),
        "14B": os.path.join("Qwen2.5-14B", "v2_transplant"), "32B": os.path.join("Qwen2.5-32B", "v2_transplant")}
RULES = ["constant", "distribute_three", "progression"]          # F1's order
RN = {"constant": "constant", "distribute_three": "dist3", "progression": "progression（混合 d）"}
DS_ = ["-2", "-1", "+1", "+2"]
SUBS = ["all", "cue", "nocue"]
SN = {"all": "全部", "cue": "有线索行", "nocue": "无线索行"}
B, NPERM = 2000, 10000
LPS = [f"lp{d}" for d in range(10)]
F1T = ["acc_vs_best", "lgt_vs_best", "acc_vs_rand", "lgt_vs_rand"]
# table A: (label in stats.json, (context, intervention, alpha, rule) for a, the same for b)
TA = [("greyed prog vs random", ("corrupted", "add_prog", 3.0, "prog"), ("corrupted", "random", 3.0, "prog")),
      ("K2 swap vs swap_const", ("full_K2", "swap", 2.0, "prog"), ("full_K2", "swap_const", 2.0, "prog")),
      ("K2 swap vs swap_rand", ("full_K2", "swap", 2.0, "prog"), ("full_K2", "swap_rand", 2.0, "prog")),
      ("greyed dist3 vs random", ("corrupted", "add_dist3", 2.0, "dist3"), ("corrupted", "random", 2.0, "dist3")),
      ("K2 vs K0 swap a=0.5", ("full_K2", "swap", 0.5, "prog"), ("full_K0", "swap", 0.5, "prog")),
      ("K2 swap a=2 vs a=0.5", ("full_K2", "swap", 2.0, "prog"), ("full_K2", "swap", 0.5, "prog"))]
TAN = {"greyed prog vs random": ("置灰 +prog α=3", "置灰 随机方向 α=3"),
       "K2 swap vs swap_const": ("完整 K=2 头内容替换 α=2", "同组头→const α=2"),
       "K2 swap vs swap_rand": ("完整 K=2 头内容替换 α=2", "随机头→prog α=2"),
       "greyed dist3 vs random": ("置灰 +dist3 α=2 答 dist3", "置灰 随机方向 α=2 答 dist3"),
       "K2 vs K0 swap a=0.5": ("完整 K=2 头内容替换 α=0.5", "K=0 头内容替换 α=0.5"),
       "K2 swap a=2 vs a=0.5": ("完整 K=2 头内容替换 α=2", "完整 K=2 头内容替换 α=0.5")}
np = pd = stats = None
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)


def load_libs():
    global np, pd, stats
    import numpy
    import pandas
    from scipy import stats as st
    np, pd, stats = numpy, pandas, st


# ---------------------------------------------------------------- statistics (as stats_analysis.py / stats_prog_resplit.py)
def wilson(k, n):
    if n == 0:
        return (float("nan"),) * 3
    z = 1.959963984540054
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def boot_mean(x):
    x = np.asarray(x, float)
    bs = x[np.random.default_rng(0).integers(0, len(x), (B, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def pair_acc(a, b):
    """paired accuracy difference a - b: bootstrap interval, exact sign test (= exact McNemar for 0/1 pairs)"""
    dlt = np.asarray(a, float) - np.asarray(b, float)
    if len(dlt) == 0:
        return None
    m, lo, hi = boot_mean(dlt)
    pos, neg = int((dlt > 0).sum()), int((dlt < 0).sum())
    p = float(stats.binomtest(pos, pos + neg, 0.5).pvalue) if pos + neg else 1.0
    return {"n": len(dlt), "m": m, "lo": lo, "hi": hi, "p": p, "pos": pos, "neg": neg}


def pair_margin(a, b):
    """paired margin difference a - b: bootstrap interval, Wilcoxon signed-rank"""
    dlt = np.asarray(a, float) - np.asarray(b, float)
    if len(dlt) == 0:
        return None
    m, lo, hi = boot_mean(dlt)
    p = float(stats.wilcoxon(dlt).pvalue) if np.any(dlt != 0) else 1.0
    return {"n": len(dlt), "m": m, "lo": lo, "hi": hi, "p": p}


def perm_diff(a, b):
    """mean(a) - mean(b), two independent groups: bootstrap interval within groups, two-sided permutation p"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return None
    obs = a.mean() - b.mean()
    r = np.random.default_rng(1)
    bs = a[r.integers(0, len(a), (B, len(a)))].mean(1) - b[r.integers(0, len(b), (B, len(b)))].mean(1)
    x = np.concatenate([a, b])
    xs = x[np.argsort(r.random((NPERM, len(x))), axis=1)]
    perm = xs[:, :len(a)].mean(1) - xs[:, len(a):].mean(1)
    p = ((np.abs(perm) >= abs(obs) - 1e-12).sum() + 1) / (NPERM + 1)
    return {"m": float(obs), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "p": float(p),
            "a": float(a.mean()), "b": float(b.mean()), "na": int(len(a)), "nb": int(len(b))}


def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = float(stats.binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0
    return n10, n01, p


def masks(cue):
    return {"all": np.ones(len(cue), bool), "cue": cue, "nocue": ~cue}


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        o = o.item()
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


# ---------------------------------------------------------------- inputs
def read_flags(path):
    """cue_flags.csv -> {(scale, task, target, item): flags}; cue rows and cue values re-derived from the prompt columns"""
    FL = pd.read_csv(path, dtype=str, keep_default_na=False)
    out, nchk = {}, 0
    for r in FL.itertuples(index=False):
        rows = [x for blk in r.context_intact.split(";") for x in blk.split("|")]
        labs = [int(c) for c in r.labels_corrupted]
        plus = r.target.startswith("plus:")
        q = r.matrix[0] if plus else r.matrix.split("|")[2][:2]
        idx = [i for i, x in enumerate(rows) if (x[0] == q if plus else x[:2] == q)]
        cue = r.has_cue_row == "True"
        vals = [int(v) for v in r.cue_value_corrupted.split("/")] if r.cue_value_corrupted else []
        if len(rows) != len(labs) or cue != bool(idx) or vals != [labs[i] for i in idx] or \
                (plus and (r.has_cue_x == "True") != cue):
            raise SystemExit(f"STOP: cue flags of {r.scale} {r.task} {r.target} item {r.item} do not follow from the prompt columns")
        nchk += 1
        ans = int(r.answer)
        alt = int(r.alt_answer) if r.alt_answer else None
        other = [labs[i] for i in range(len(labs)) if i not in idx and labs[i] != ans and labs[i] != alt and labs[i] not in vals]
        out[(r.scale, r.task, r.target, int(r.item))] = {
            "cue": cue, "vals": vals, "vals_intact": [int(v) for v in r.cue_value_intact.split("/")] if r.cue_value_intact else [],
            "answer": ans, "alt": alt, "other": other, "where": r.cue_where, "matrix": r.matrix, "d": r.d,
            "full_correct": r.full_correct, "source": r.source}
    return out, nchk


def load_items(res, s):
    df = pd.read_csv(os.path.join(res, "srvA_1108", f"Qwen2.5-{s}", "stats_eval", "items.csv.gz"), dtype={"matrix": str})
    lp, ans = df[LPS].to_numpy(), df.answer.to_numpy().astype(int)
    i = np.arange(len(df))
    oth = lp.copy()
    oth[i, ans] = -np.inf
    isd = df.top_is_digit.astype(bool).to_numpy()
    df["margin"] = lp[i, ans] - oth.max(1)
    df["correct"] = isd & (lp.argmax(1) == ans)
    df["top1"] = np.where(isd, lp.argmax(1), -1)            # the top-1 token's digit, -1 if it is no digit
    return df


def item_table(df, task, target, alpha):
    """stats_analysis.py's item_table plus the top-1 digit: items x conditions, items solved in full context only"""
    d = df[(df.task == task) & (df.target == target) & (df.alpha == alpha) & df.full_correct.astype(bool)]
    C = d.pivot(index="item", columns="cond", values="correct").astype(float)
    M = d.pivot(index="item", columns="cond", values="margin")
    T = d.pivot(index="item", columns="cond", values="top1").astype(int)
    return C, M, T


def copy_stats(info, cue, tops):
    """cue items whose cue row shows a wrong value: top-1 = that value (copy), top-1 = answer, baseline (top-1 = the third
    cell of one of the item's other rows); tops: {name: top-1 digits aligned with info}"""
    elig = [i for i, x in enumerate(info) if x["cue"] and any(v != x["answer"] for v in x["vals"])]
    nocue = [i for i, x in enumerate(info) if not x["cue"]]
    out = {"n_cue": int(np.sum(cue)), "n_elig": len(elig), "n_two_rows": int(sum(len(info[i]["vals"]) > 1 for i in elig))}
    for nm, t in tops.items():
        t = np.asarray(t, int)
        k = sum(int(t[i]) in [v for v in info[i]["vals"] if v != info[i]["answer"]] for i in elig)
        c = sum(int(t[i]) == info[i]["answer"] for i in elig)
        base = [np.mean([int(t[i]) == v for v in info[i]["other"]]) for i in elig if info[i]["other"]]
        bnc = [np.mean([int(t[i]) == v for v in info[i]["other"]]) for i in nocue if info[i]["other"]]
        out[nm] = {"copy": [int(k), len(elig)], "correct": [int(c), len(elig)],
                   "base": float(np.mean(base)) if base else None, "n_base": len(base),
                   "base_nocue": float(np.mean(bnc)) if bnc else None, "n_base_nocue": len(bnc)}
    return out


# ---------------------------------------------------------------- F1, F2
def f1_rule(s, df, r, FLAG):
    C, M, T = item_table(df, "v1", r, 1.0)
    if f"fv:{r}" not in C:
        return None
    others = [c for c in C.columns if (c.startswith("fv:") and c not in (f"fv:{r}", "fv:copy")) or c == "ctrl:mean_of_rules"]
    best = max(others, key=lambda c: C[c].mean())               # as F1: chosen on all items
    rnd = [c for c in C.columns if c.startswith("random")]
    info = [FLAG[(s, "v1", r, int(i))] for i in C.index]
    cue = np.array([x["cue"] for x in info], bool)
    oc, om = C[f"fv:{r}"].to_numpy(float), M[f"fv:{r}"].to_numpy(float)
    bc, bm = C[best].to_numpy(float), M[best].to_numpy(float)
    rc, rm = C[rnd].mean(axis=1).to_numpy(float), M[rnd].mean(axis=1).to_numpy(float)
    nc = C["none"].to_numpy(float)
    absd = np.array([abs(int(x["matrix"][1]) - int(x["matrix"][0])) for x in info]) if r == "progression" else None
    e = {"best_other": best, "random_vectors": rnd, "sub": {}}
    for sub, msk in masks(cue).items():
        n = int(msk.sum())
        if n == 0:
            e["sub"][sub] = None
            continue
        x = {"n": n, "none": [int(nc[msk].sum()), n], "own": [int(oc[msk].sum()), n], "best": [int(bc[msk].sum()), n],
             "random": float(rc[msk].mean()),
             "acc_vs_best": pair_acc(oc[msk], bc[msk]), "lgt_vs_best": pair_margin(om[msk], bm[msk]),
             "acc_vs_rand": pair_acc(oc[msk], rc[msk]), "lgt_vs_rand": pair_margin(om[msk], rm[msk])}
        if absd is not None:
            x["n_absd2"] = int((absd[msk] == 2).sum())
        bsub = max(others, key=lambda c: C[c].to_numpy(float)[msk].mean())
        x["best_in_subset"] = bsub
        if bsub != best:
            bb = C[bsub].to_numpy(float)
            x["best_in_subset_acc"] = [int(bb[msk].sum()), n]
            x["acc_vs_best_in_subset"] = pair_acc(oc[msk], bb[msk])
            x["lgt_vs_best_in_subset"] = pair_margin(om[msk], M[bsub].to_numpy(float)[msk])
        e["sub"][sub] = x
    e["diff"] = {"none": perm_diff(nc[cue], nc[~cue]), "own": perm_diff(oc[cue], oc[~cue]), "best": perm_diff(bc[cue], bc[~cue]),
                 "acc_vs_best": perm_diff((oc - bc)[cue], (oc - bc)[~cue]), "lgt_vs_best": perm_diff((om - bm)[cue], (om - bm)[~cue]),
                 "acc_vs_rand": perm_diff((oc - rc)[cue], (oc - rc)[~cue]), "lgt_vs_rand": perm_diff((om - rm)[cue], (om - rm)[~cue])}
    e["copy"] = copy_stats(info, cue, {"none": T["none"].to_numpy(), "own": T[f"fv:{r}"].to_numpy(), "best": T[best].to_numpy()})
    return e


def f2_prog(s, df, FLAG, alpha):
    P = {k: [] for k in ("own", "pool", "none", "mo", "mp", "tn", "to", "tp")}
    info, nd = [], {}
    for d in DS_:
        C, M, T = item_table(df, "v2", f"prog:{d}", alpha)
        nd[d] = len(C)
        if not len(C):
            continue
        info += [FLAG[(s, "v2", f"prog:{d}", int(i))] for i in C.index]
        for k_, src, col in (("own", C, f"prog:{d}"), ("pool", C, "prog:pooled"), ("none", C, "none"), ("mo", M, f"prog:{d}"),
                             ("mp", M, "prog:pooled"), ("tn", T, "none"), ("to", T, f"prog:{d}"), ("tp", T, "prog:pooled")):
            P[k_].append(src[col].to_numpy())
    P = {k_: np.concatenate(v) for k_, v in P.items()}
    own, pool, none_, mo, mp = (P[k_].astype(float) for k_ in ("own", "pool", "none", "mo", "mp"))
    cue = np.array([x["cue"] for x in info], bool)
    dd = np.array([int(x["d"]) for x in info])
    e = {"n_by_d": nd, "sub": {}}
    for sub, msk in masks(cue).items():
        n = int(msk.sum())
        if n == 0:
            e["sub"][sub] = None
            continue
        e["sub"][sub] = {"n": n, "n_by_d": {d: int((dd[msk] == int(d)).sum()) for d in DS_},
                         "none": [int(none_[msk].sum()), n], "own": [int(own[msk].sum()), n], "pooled": [int(pool[msk].sum()), n],
                         "acc": pair_acc(own[msk], pool[msk]), "lgt": pair_margin(mo[msk], mp[msk])}
    e["diff"] = {"none": perm_diff(none_[cue], none_[~cue]), "own": perm_diff(own[cue], own[~cue]),
                 "pooled": perm_diff(pool[cue], pool[~cue]),
                 "acc": perm_diff((own - pool)[cue], (own - pool)[~cue]), "lgt": perm_diff((mo - mp)[cue], (mo - mp)[~cue])}
    e["copy"] = copy_stats(info, cue, {"none": P["tn"], "own": P["to"], "pooled": P["tp"]})
    return e


def f2_plus(s, df, FLAG, alpha):
    same, diff, ms, mdf, cx, nk = [], [], [], [], [], {}
    for k in DS_:
        C, M, T = item_table(df, "v2", f"plus:{k}", alpha)
        nk[k] = len(C)
        o = [f"prog:{j}" for j in DS_ if j != k]
        same.append(C[f"prog:{k}"].to_numpy(float)), diff.append(C[o].mean(axis=1).to_numpy(float))
        ms.append(M[f"prog:{k}"].to_numpy(float)), mdf.append(M[o].mean(axis=1).to_numpy(float))
        cx += [FLAG[(s, "v2", f"plus:{k}", int(i))]["cue"] for i in C.index]
    same, diff, ms, mdf = (np.concatenate(x) for x in (same, diff, ms, mdf))
    cx = np.array(cx, bool)
    e = {"n_by_k": nk, "n_cue_x": int(cx.sum()), "sub": {}}
    for sub, msk in masks(cx).items():
        n = int(msk.sum())
        e["sub"][sub] = None if n == 0 else {"n": n, "same": float(same[msk].mean()), "diff": float(diff[msk].mean()),
                                              "acc": pair_acc(same[msk], diff[msk]), "lgt": pair_margin(ms[msk], mdf[msk])}
    return e


# ---------------------------------------------------------------- table A
def table_a(res, s, FLAG):
    t = pd.read_csv(os.path.join(res, TDIR[s], "transplant_items.csv"), dtype={"top": str}, keep_default_na=False)

    def piv(ctx, iv, a, col="follow"):
        return t[(t.context == ctx) & (t.intervention == iv) & (t.alpha == a)].set_index("item")[col].sort_index()

    pairs = [(lab, (piv(*a[:3]) == a[3]), (piv(*b[:3]) == b[3])) for lab, a, b in TA]
    items = pairs[0][1].index
    if not all(list(a.index) == list(items) == list(b.index) for _, a, b in pairs) or list(items) != list(range(100)):
        raise SystemExit(f"STOP: {s} transplant_items.csv does not have items 0..99 in every table A condition")
    info = [FLAG[(s, "transplant", "dist3|prog", int(i))] for i in items]
    cue = np.array([x["cue"] for x in info], bool)
    e = {"n_cue": int(cue.sum()), "cue_items": [int(i) for i in np.array(items)[cue]], "sub": {}}
    fol = piv("corrupted", "none", 0.0)
    for sub, msk in masks(cue).items():
        n = int(msk.sum())
        rs = []
        for lab, a, b in pairs:
            av, bv = a.to_numpy()[msk], b.to_numpy()[msk]
            n10, n01, p = mcnemar(av, bv)
            rs.append({"label": lab, "a": [int(av.sum()), n], "b": [int(bv.sum()), n], "n10": n10, "n01": n01, "p": p})
        for x, q in zip(rs, holm([x["p"] for x in rs])):
            x["p_holm"] = q
        f = fol.to_numpy()[msk]
        e["sub"][sub] = {"n": n, "tests": rs, "none_corrupted": {k: int((f == k).sum()) for k in ("prog", "dist3", "other")}}
    e["diff"] = {lab: perm_diff((a.to_numpy(float) - b.to_numpy(float))[cue], (a.to_numpy(float) - b.to_numpy(float))[~cue])
                 for lab, a, b in pairs}
    # the cue items one by one: top-1 under the conditions of table A
    conds = [("corrupted", "none", 0.0), ("corrupted", "add_dist3", 2.0), ("corrupted", "add_prog", 3.0), ("corrupted", "random", 2.0),
             ("corrupted", "random", 3.0), ("full_K2", "none", 0.0), ("full_K2", "swap", 0.5), ("full_K2", "swap", 2.0),
             ("full_K0", "swap", 0.5)]
    tops = {c: piv(*c, col="top") for c in conds}
    e["items"] = [{"item": int(i), "d": int(x["d"]), "a": x["answer"], "a3d": x["alt"], "where": x["where"], "cue_corrupted": x["vals"],
                   "cue_intact": x["vals_intact"], "top": {f"{c[0]}|{c[1]}|{c[2]:g}": str(tops[c].loc[i]) for c in conds}}
                  for i, x in zip(items, info) if x["cue"]]
    # copy: corrupted prompt, top-1 = the cue row's (wrong) value
    digit = lambda v: int(v) if len(v) == 1 and v.isdigit() else -1
    e["copy"] = copy_stats(info, cue, {f"{c[1]}|{c[2]:g}": np.array([digit(v) for v in tops[c].to_numpy()])
                                       for c in conds if c[0] == "corrupted"})
    return e


# ---------------------------------------------------------------- self-check against stats.json
def close(x, y):
    if x is None or y is None:
        return x is None and y is None
    if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
        return True
    return x == y or math.isclose(x, y, rel_tol=1e-9, abs_tol=0.0)


def self_check(R, J):
    msgs, cid = [], {"acc": [0.0], "lgt": [0.0]}

    def chk(cond, what):
        if not cond:
            raise SystemExit(f"STOP: all-items recomputation differs from stats.json: {what}")

    def test(mine, ref, what):
        chk(close(mine["m"], ref[0]) and close(mine["p"], ref[3]), f"{what} point estimate / raw p ({mine['m']}, {mine['p']} vs {ref[0]}, {ref[3]})")
        cid["lgt" if "lgt" in what else "acc"].append(max(abs(mine["lo"] - ref[1]), abs(mine["hi"] - ref[2])))

    for s in SIZES:
        F = J["heldout"][s]
        for r in RULES:
            e, ref = R["F1"][s][r], F["v1"][r]
            a = e["sub"]["all"]
            chk(a["n"] == ref["n"] and e["best_other"] == ref["best_other"], f"{s} {r} n / best other")
            for k_ in ("none", "own", "best"):
                chk(close(a[k_][0] / a[k_][1], ref[k_][0]), f"{s} {r} {k_}")
            chk(close(a["random"], ref["random"]), f"{s} {r} random")
            for t in F1T:
                test(a[t], ref[t], f"{s} {r} {t}")
                chk(close(a[t]["p_holm"], ref[t + "_holm"]), f"{s} {r} {t} Holm p")
        v, a, pl = F["v2"], R["F2"][s]["3"]["sub"]["all"], R["plus"][s]["3"]["sub"]["all"]
        chk(R["F2"][s]["3"]["n_by_d"] == v["n_prog_by_d"] and R["plus"][s]["3"]["n_by_k"] == v["n_plus_by_k"], f"{s} v2 n by d / k")
        chk(close(a["none"][0] / a["n"], v["none"]) and close(a["own"][0] / a["n"], v["own"]) and close(a["pooled"][0] / a["n"], v["pooled"]),
            f"{s} v2 accuracies")
        chk(close(pl["same"], v["same"]) and close(pl["diff"], v["diff"]), f"{s} +k accuracies")
        for mine, k_ in ((a["acc"], "acc_own_vs_pooled"), (a["lgt"], "lgt_own_vs_pooled"), (pl["acc"], "acc_same_vs_diff"), (pl["lgt"], "lgt_same_vs_diff")):
            test(mine, v[k_], f"{s} {k_}")
            chk(close(mine["p_holm"], v[k_ + "_holm"]), f"{s} {k_} Holm p")
        msgs.append(f"{s}：全部题上重算的 F1（3 条规则 × 4 个检验）和 F2（4 个检验）和 `stats.json` 一致：n、各准确率、"
                    f"“其他最高”是哪个向量、点估计、原始 p、Holm p")
        ta = J[f"transplant_{s}"]
        for x in R["A"][s]["sub"]["all"]["tests"]:
            ref = ta[x["label"]]
            chk(close(x["a"][0] / x["a"][1], ref["a"][0]) and close(x["b"][0] / x["b"][1], ref["b"][0]) and x["n10"] == ref["n10"]
                and x["n01"] == ref["n01"] and close(x["p"], ref["p_exact"]) and close(x["p_holm"], ref["p_holm"]), f"{s} table A {x['label']}")
        msgs.append(f"{s}：全部 100 题上重算的表 A（6 个检验）和 `stats.json` 一致：两边的比例、结果不一致的题数、原始 p、Holm p")
    return msgs, {k_: max(v) for k_, v in cid.items()}


# ---------------------------------------------------------------- main computation
def compute(res, out, flags_path, stats_json):
    load_libs()
    log("libraries loaded")
    FLAG, nchk = read_flags(flags_path)
    checks = [f"`cue_flags.csv` 共 {nchk} 行：每行的 has_cue_row（+k 题是 has_cue_x）和打乱版的线索值都能从 context_intact / "
              f"labels_corrupted 两列重算出来，全部一致"]
    R = {"F1": {}, "F2": {}, "plus": {}, "A": {}, "n_flags": nchk}
    for s in SIZES:
        df = load_items(res, s)
        g = df.groupby(["task", "target", "item"]).agg(matrix=("matrix", "first"), answer=("answer", "first"),
                                                       fc=("full_correct", "first"))
        keys = {(s, t_, g_, int(i)) for t_, g_, i in g.index}
        have = {k_ for k_ in FLAG if k_[0] == s and FLAG[k_]["source"] == "stats_eval"}
        if keys != have:
            raise SystemExit(f"STOP: {s}: item keys of items.csv.gz and cue_flags.csv differ ({len(keys)} vs {len(have)})")
        bad = [k_ for k_, r_ in zip(g.index, g.itertuples(index=False))
               if FLAG[(s, *k_[:2], int(k_[2]))]["matrix"] != r_.matrix or FLAG[(s, *k_[:2], int(k_[2]))]["answer"] != int(r_.answer)
               or FLAG[(s, *k_[:2], int(k_[2]))]["full_correct"] != str(bool(r_.fc))]
        if bad:
            raise SystemExit(f"STOP: {s}: matrix / answer / full_correct differ between items.csv.gz and cue_flags.csv: {bad[:3]}")
        checks.append(f"{s}：`items.csv.gz`（{len(df)} 行，{len(keys)} 道题）和 `cue_flags.csv` 的题号集合、矩阵、答案、full_correct 全部一致")
        R["F1"][s] = {r: f1_rule(s, df, r, FLAG) for r in RULES}
        R["F2"][s] = {str(int(a)): f2_prog(s, df, FLAG, a) for a in (3.0, 1.0)}
        R["plus"][s] = {str(int(a)): f2_plus(s, df, FLAG, a) for a in (3.0, 1.0)}
        # Holm within the model and subset over section F's 16 tests (F1 3 x 4, F2 alpha 3 x 2, +k alpha 3 x 2)
        for sub in SUBS:
            fam = [R["F1"][s][r]["sub"][sub][t] for r in RULES if R["F1"][s][r] and R["F1"][s][r]["sub"][sub] for t in F1T]
            for blk in (R["F2"][s]["3"]["sub"][sub], R["plus"][s]["3"]["sub"][sub]):
                if blk:
                    fam += [blk["acc"], blk["lgt"]]
            for x, q in zip(fam, holm([x["p"] for x in fam])):
                x["p_holm"], x["holm_family"] = q, len(fam)
        R["A"][s] = table_a(res, s, FLAG)
        log(f"{s} done")
        del df
    J = json.load(open(stats_json))
    msgs, cid = self_check(R, J)
    checks += msgs
    checks.append(f"全部题上的 bootstrap 区间和 `stats_tables.md` F1、F2 比，端点最多差 {100 * cid['acc']:.1f} 个百分点（准确率）、"
                  f"{cid['lgt']:.3f} nats（logit 差），来自重抽样的随机数不同")
    R["ci_max_diff"] = cid
    R["checks"] = checks
    R["files"] = {"flags": os.path.relpath(flags_path, ROOT), "stats_json": os.path.relpath(stats_json, ROOT),
                  "items": "results/srvA_1108/Qwen2.5-<size>/stats_eval/items.csv.gz",
                  "transplant": {s: os.path.join("results", TDIR[s], "transplant_items.csv") for s in SIZES}}
    R["settings"] = {"bootstrap": B, "permutations": NPERM}
    return clean(R)


# ---------------------------------------------------------------- markdown (standard library only)
def pc(x):
    return "—" if x is None else f"{100 * x:.0f}%"


def acc(v):
    return "—" if not v or not v[1] else f"{100 * v[0] / v[1]:.0f}%"


def fd(t, pct=True):
    if not t:
        return "—"
    f = (lambda x: f"{100 * x:+.0f}") if pct else (lambda x: f"{x:+.2f}")
    if t.get("lo") is None:
        return f(t["m"])
    return f"{f(t['m'])} [{f(t['lo'])}, {f(t['hi'])}]"


def fp(p):
    return "—" if p is None else ("< 0.001" if p < 1e-3 else f"{p:.3f}")


def hp(t):
    return "—" if not t else fp(t.get("p_holm", t["p"]))


def rp(t):
    return "—" if not t else fp(t["p"])


def vec(name):
    return name.replace("fv:", "").replace("ctrl:", "")


def write_md(R, path, summary):
    md = []
    hdr = lambda h: md.extend([h, "|" + "---|" * (h.count("|") - 1)])
    md.append("# 线索行拆分：留出重测（F1、F2）和规则移植（表 A）（P7 cue_split，11/09）\n")
    md.append("线索行：打乱版提示里，有一行上下文（示例矩阵或查询矩阵的前两行）的前两格和查询行的前两格 (q0, q1) 相同。打乱只换第三格，"
              "所以这一行在查询行的模式旁边写着一个错答案（P1 复查发现模型会照抄）。+k 任务对应的是 x = q 的示例行。"
              "每题有没有线索行来自 `cue_flags.csv`（按原种子重放出题，和存下的数据逐题核对过）。"
              "这里把 F1、F2 和表 A 的每个比较在全部题、有线索行的题、无线索行的题上分别重算。不需要模型。\n")
    md.extend(summary)
    md.append("")
    # ---- 1. main conclusions
    md.append("## 1. 主要结论：全部题和无线索行的题\n")
    md.append("每格是准确率差（百分点，[ ] 是 bootstrap 95% 区间）或 logit 差（nats）；表 A 是两种干预的比例差，不给区间。"
              "“p” 是 Holm 校正后的 p：F1、F2 每个模型每个子集 16 个检验一组（有线索行的子集没有 +k 题，14 个），表 A 每个模型每个子集 6 个检验一组。"
              "“无 − 全部”是去掉线索行以后效应变了多少。“有 − 无”是有线索行的题减无线索行的题的效应差，"
              "[ ] 是两组各自重抽的 bootstrap 区间，p 是置换检验（10000 次），未校正。\n")
    hdr("| 结论 | 规模 | 全部：效应 | p | 无线索行：n | 效应 | p | 无 − 全部 | 有线索行：n | 效应 | 有 − 无 | p |")
    for lab, f in main_rows(R):
        for s in SIZES:
            a, nc_, cu, dif, unit = f(s)
            chg = fd({"m": nc_["m"] - a["m"]}, unit) if a and nc_ else "—"
            md.append(f"| {lab} | {s} | {fd(a, unit)} | {hp(a)} | {nc_['n'] if nc_ else 0} | {fd(nc_, unit)} | {hp(nc_)} | {chg} | "
                      f"{cu['n'] if cu else 0} | {fd(cu, unit)} | {fd(dif, unit)} | {rp(dif)} |")
    md.append("")
    # ---- 2. F1
    md.append("## 2. F1：规则向量的恢复和特异性（打乱上下文，k=10，α=1），按线索行拆开\n")
    md.append("“其他最高”沿用 F1 在全部题上选的向量（是哪个写在比例后面），子集里不重选；子集里重选的结果在 2.4。"
              "准确率是答对的题所占比例；差的 p 是 Holm 校正后的（同第 1 节）。progression 行的 n 后面括号里是 |d|=2 的题数。\n")
    hdr("| 规模 | 规则 | 题 | n | 不注入 | 自己的向量 | 其他最高 | 随机头 | 自己 − 其他最高：准确率 | p | logit 差 | p | 自己 − 随机头：准确率 | p | logit 差 | p |")
    for s in SIZES:
        for r in RULES:
            e = R["F1"][s][r]
            for sub in SUBS:
                x = e["sub"][sub]
                if not x:
                    md.append(f"| {s} | {RN[r]} | {SN[sub]} | 0 |" + " — |" * 12)
                    continue
                nn = f"{x['n']}（{x['n_absd2']}）" if "n_absd2" in x else str(x["n"])
                md.append(f"| {s} | {RN[r]} | {SN[sub]} | {nn} | {acc(x['none'])} | {acc(x['own'])} | {acc(x['best'])}（{vec(e['best_other'])}） | "
                          f"{pc(x['random'])} | {fd(x['acc_vs_best'])} | {hp(x['acc_vs_best'])} | {fd(x['lgt_vs_best'], False)} | {hp(x['lgt_vs_best'])} | "
                          f"{fd(x['acc_vs_rand'])} | {hp(x['acc_vs_rand'])} | {fd(x['lgt_vs_rand'], False)} | {hp(x['lgt_vs_rand'])} |")
    md.append("")
    md.append("### 2.2 有线索行减无线索行（F1）\n")
    md.append("两组题的均值差，[ ] 是两组各自重抽的 bootstrap 区间，p 是置换检验，未校正。\n")
    hdr("| 规模 | 规则 | n（有 / 无） | 不注入：有 / 无 | 差 | p | 自己的向量：有 / 无 | 差 | p | 自己 − 其他最高（准确率）：有 / 无 | 差 | p | logit 差：有 / 无 | 差 | p |")
    for s in SIZES:
        for r in RULES:
            D = R["F1"][s][r]["diff"]
            if not D["none"]:
                continue
            md.append(f"| {s} | {RN[r]} | {D['none']['na']} / {D['none']['nb']} | {pc(D['none']['a'])} / {pc(D['none']['b'])} | {fd(D['none'])} | {rp(D['none'])} | "
                      f"{pc(D['own']['a'])} / {pc(D['own']['b'])} | {fd(D['own'])} | {rp(D['own'])} | "
                      f"{100 * D['acc_vs_best']['a']:+.0f} / {100 * D['acc_vs_best']['b']:+.0f} | {fd(D['acc_vs_best'])} | {rp(D['acc_vs_best'])} | "
                      f"{D['lgt_vs_best']['a']:+.2f} / {D['lgt_vs_best']['b']:+.2f} | {fd(D['lgt_vs_best'], False)} | {rp(D['lgt_vs_best'])} |")
    md.append("")
    md.append("### 2.3 照抄线索格（F1 的有线索行的题）\n")
    md.append("只算线索格（打乱版）是错答案的题。“照抄”：top-1 就是线索格里的数；“别的行”：top-1 等于这道题另一行上下文的第三格的比例"
              "（这道题其余各行平均，只算第三格既不是答案、也不是线索值的行），作为对照。“无线索行的题：别的行”是同样的对照算在无线索行的题上。\n")
    hdr("| 规模 | 规则 | 有线索行 | 线索格是错答案 | 两条线索行 | 不注入：答对 | 不注入：照抄 | 不注入：别的行 | 无线索行的题：别的行 | 自己的向量：答对 | 照抄 | 其他最高：答对 | 照抄 |")
    for s in SIZES:
        for r in RULES:
            c = R["F1"][s][r]["copy"]
            md.append(f"| {s} | {RN[r]} | {c['n_cue']} | {c['n_elig']} | {c['n_two_rows']} | {acc(c['none']['correct'])} | {acc(c['none']['copy'])} | "
                      f"{pc(c['none']['base'])} | {pc(c['none']['base_nocue'])} | {acc(c['own']['correct'])} | {acc(c['own']['copy'])} | "
                      f"{acc(c['best']['correct'])} | {acc(c['best']['copy'])} |")
    md.append("")
    md.append("### 2.4 子集里重选“其他最高”\n")
    rows = []
    for s in SIZES:
        for r in RULES:
            e = R["F1"][s][r]
            for sub in ("cue", "nocue"):
                x = e["sub"][sub]
                if x and x["best_in_subset"] != e["best_other"]:
                    rows.append(f"| {s} | {RN[r]} | {SN[sub]} | {x['n']} | {vec(e['best_other'])} → {vec(x['best_in_subset'])} | "
                                f"{acc(x['best'])} → {acc(x['best_in_subset_acc'])} | {fd(x['acc_vs_best_in_subset'])} | {rp(x['acc_vs_best_in_subset'])} | "
                                f"{fd(x['lgt_vs_best_in_subset'], False)} | {rp(x['lgt_vs_best_in_subset'])} |")
    if rows:
        md.append("在子集里按准确率重选其他最高的向量，只列和 F1 选的不同的格（p 未校正）。\n")
        hdr("| 规模 | 规则 | 题 | n | 其他最高（F1 → 子集里重选） | 它的准确率 | 自己 − 重选的：准确率 | p | logit 差 | p |")
        md.extend(rows)
    else:
        md.append("在有线索行、无线索行的子集里重选，选出的都和 F1 是同一个向量。")
    md.append("")
    # ---- 3. F2
    md.append("## 3. F2：progression 按 d 的向量 vs 合并向量；v_prog,d → +k\n")
    md.append("progression 的题（示例和题目同 d）四个 d 合并，n 后面括号里是 d = −2 / −1 / +1 / +2 的题数。α=3 是 F2 的设定，"
              "p 是 Holm 校正后的（同第 1 节）；α=1 的 p 未校正。\n")
    hdr("| 规模 | α | 题 | n（按 d） | 不注入 | 同 d 的 v_prog | 合并的 v_prog | 差：准确率 | p | logit 差 | p |")
    for a_ in ("3", "1"):
        for s in SIZES:
            for sub in SUBS:
                x = R["F2"][s][a_]["sub"][sub]
                if not x:
                    continue
                pz = hp if a_ == "3" else rp
                md.append(f"| {s} | {a_} | {SN[sub]} | {x['n']}（{' / '.join(str(x['n_by_d'][d]) for d in DS_)}） | {acc(x['none'])} | {acc(x['own'])} | "
                          f"{acc(x['pooled'])} | {fd(x['acc'])} | {pz(x['acc'])} | {fd(x['lgt'], False)} | {pz(x['lgt'])} |")
    md.append("")
    md.append("### 3.2 有线索行减无线索行（F2 progression）\n")
    md.append("同 2.2，p 未校正。\n")
    hdr("| 规模 | α | n（有 / 无） | 不注入：有 / 无 | 差 | p | 同 d：有 / 无 | 差 | p | 合并：有 / 无 | 差 | p | 同 d − 合并（准确率）：有 / 无 | 差 | p | logit 差：有 / 无 | 差 | p |")
    for a_ in ("3", "1"):
        for s in SIZES:
            D = R["F2"][s][a_]["diff"]
            md.append(f"| {s} | {a_} | {D['none']['na']} / {D['none']['nb']} | {pc(D['none']['a'])} / {pc(D['none']['b'])} | {fd(D['none'])} | {rp(D['none'])} | "
                      f"{pc(D['own']['a'])} / {pc(D['own']['b'])} | {fd(D['own'])} | {rp(D['own'])} | "
                      f"{pc(D['pooled']['a'])} / {pc(D['pooled']['b'])} | {fd(D['pooled'])} | {rp(D['pooled'])} | "
                      f"{100 * D['acc']['a']:+.0f} / {100 * D['acc']['b']:+.0f} | {fd(D['acc'])} | {rp(D['acc'])} | "
                      f"{D['lgt']['a']:+.2f} / {D['lgt']['b']:+.2f} | {fd(D['lgt'], False)} | {rp(D['lgt'])} |")
    md.append("")
    md.append("### 3.3 照抄线索格（F2 progression 的有线索行的题）\n")
    md.append("定义同 2.3。\n")
    hdr("| 规模 | α | 有线索行 | 线索格是错答案 | 两条线索行 | 不注入：答对 | 不注入：照抄 | 不注入：别的行 | 无线索行的题：别的行 | 同 d：答对 | 照抄 | 合并：答对 | 照抄 |")
    for a_ in ("3", "1"):
        for s in SIZES:
            c = R["F2"][s][a_]["copy"]
            md.append(f"| {s} | {a_} | {c['n_cue']} | {c['n_elig']} | {c['n_two_rows']} | {acc(c['none']['correct'])} | {acc(c['none']['copy'])} | "
                      f"{pc(c['none']['base'])} | {pc(c['none']['base_nocue'])} | {acc(c['own']['correct'])} | {acc(c['own']['copy'])} | "
                      f"{acc(c['pooled']['correct'])} | {acc(c['pooled']['copy'])} |")
    md.append("")
    md.append("### 3.4 v_prog,d → +k（k 相同 vs k 不同）\n")
    md.append("+k 题按 has_cue_x（有 x = q 的示例行）拆：四个规模、两个 α 都是 0 道，所以无线索行的子集就是全部题，结果和 F2 相同。"
              "α=3 的 p 是 Holm 校正后的，α=1 未校正。\n")
    hdr("| 规模 | α | n | 有 x = q 的示例行 | k 相同 | k 不同 | 差：准确率 | p | logit 差 | p |")
    for a_ in ("3", "1"):
        for s in SIZES:
            e = R["plus"][s][a_]
            x = e["sub"]["all"]
            pz = hp if a_ == "3" else rp
            md.append(f"| {s} | {a_} | {x['n']} | {e['n_cue_x']} | {pc(x['same'])} | {pc(x['diff'])} | {fd(x['acc'])} | {pz(x['acc'])} | "
                      f"{fd(x['lgt'], False)} | {pz(x['lgt'])} |")
    md.append("")
    # ---- 4. table A
    md.append("## 4. 表 A：规则移植（Webb 题），按线索行拆开\n")
    md.append("线索行看 K=2 的提示（打乱版和完整 K=2 用同一对示例）；K=0 的提示没有示例，也没有线索行。格子是 题数 / n，"
              "p 是 McNemar 精确检验，每个模型每个子集的 6 个检验做 Holm 校正。14B 和 32B 是同一批题。\n")
    hdr("| 规模 | 题 | n | 置灰 +prog α=3 | 置灰 随机方向 α=3 | p | 完整 K=2 头内容替换 α=2 | 同组头→const α=2 | p | 随机头→prog α=2 | p | "
        "置灰 +dist3 α=2 答 dist3 | 置灰 随机方向 α=2 答 dist3 | p | 完整 K=2 头内容替换 α=0.5 | K=0 头内容替换 α=0.5 | p | 置灰不注入：答 prog / dist3 / 其他 |")
    for s in SIZES:
        for sub in SUBS:
            x = R["A"][s]["sub"][sub]
            t = {y["label"]: y for y in x["tests"]}
            kn = lambda v: f"{v[0]}/{v[1]}"
            g, k2c, k2r, d3, k0 = (t[k_] for k_ in ("greyed prog vs random", "K2 swap vs swap_const", "K2 swap vs swap_rand",
                                                    "greyed dist3 vs random", "K2 vs K0 swap a=0.5"))
            nn = x["none_corrupted"]
            md.append(f"| {s} | {SN[sub]} | {x['n']} | {kn(g['a'])} | {kn(g['b'])} | {fp(g['p_holm'])} | {kn(k2c['a'])} | {kn(k2c['b'])} | {fp(k2c['p_holm'])} | "
                      f"{kn(k2r['b'])} | {fp(k2r['p_holm'])} | {kn(d3['a'])} | {kn(d3['b'])} | {fp(d3['p_holm'])} | {kn(k0['a'])} | {kn(k0['b'])} | "
                      f"{fp(k0['p_holm'])} | {nn['prog']} / {nn['dist3']} / {nn['other']} |")
    md.append("")
    md.append("表 A 的第 6 个检验（完整 K=2 头内容替换 α=2 对 α=0.5）也一起拆了、一起校正，数字在 `cue_split.json`。\n")
    md.append("### 4.2 带线索行的移植题，逐题\n")
    md.append("a 是 dist3 的答案，a+3d 是 progression 的答案。后面各列是 top-1。\n")
    hdr("| 规模 | 题号 | d | a / a+3d | 线索行 | 线索格：打乱 / 完整 | 置灰：不注入 | +dist3 α=2 | +prog α=3 | 随机 α=2 / α=3 | 完整 K=2：不注入 | 头替换 α=0.5 / α=2 | K=0 头替换 α=0.5 |")
    for s in SIZES:
        for it in R["A"][s]["items"]:
            tp = it["top"]
            md.append(f"| {s} | {it['item']} | {it['d']:+d} | {it['a']} / {it['a3d']} | {it['where']} | {'/'.join(map(str, it['cue_corrupted']))} / "
                      f"{'/'.join(map(str, it['cue_intact']))} | {tp['corrupted|none|0']} | {tp['corrupted|add_dist3|2']} | {tp['corrupted|add_prog|3']} | "
                      f"{tp['corrupted|random|2']} / {tp['corrupted|random|3']} | {tp['full_K2|none|0']} | {tp['full_K2|swap|0.5']} / {tp['full_K2|swap|2']} | "
                      f"{tp['full_K0|swap|0.5']} |")
    md.append("")
    # ---- 5. method and checks
    md.append("## 5. 方法和核对\n")
    md.append("- 题：和 F1、F2 一样只用完整上下文答对的留出题（`full_correct`）；答对 = top-1 token 是答案数字；"
              "logit 差 = log P(答案) − 其余 9 个数字里最大的 log P（nats）。定义和 `stats_analysis.py` F 节、表 A 相同。")
    md.append("- 检验：准确率差用逐题差值的精确符号检验（两边都是 0/1 时就是精确 McNemar），logit 差用 Wilcoxon 符号秩检验，"
              "区间是对题目 bootstrap 2000 次（每个比较固定种子 0）；Holm 校正见第 1 节。有线索行 vs 无线索行是两组不同的题："
              "均值差、两组各自重抽的 bootstrap 区间、置换检验 10000 次（双侧），和 `stats_prog_resplit.py` 的做法一样。")
    md.append("- 线索标记：`cue_flags.csv` 的 `has_cue_row`（+k 题是 `has_cue_x`），脚本里又从 `context_intact` / `labels_corrupted` 两列重算了一遍。"
              "移植题的标记属于 K=2 的提示。线索行有没有只取决于两个示例怎么抽（示例和查询矩阵分开抽，只排除和查询矩阵相同的示例）："
              "constant 是两个示例里有没有用到 q0 这个数，progression 是有没有同 d、同起点的行（|d|=2 的起点少，更容易有）。")
    md.append("- 只拆了 Qwen2.5 的四个规模（`cue_flags.csv` 只标了这四个）；F 节里的 Llama-8B 没有拆。")
    md.append("- 核对（任何一项不符就停下）：")
    for c in R["checks"]:
        md.append(f"  - {c}")
    md.append("")
    md.append("重跑：在 `02_rpm_rule_fv/` 下 `python -I -B p7/cue_split.py`（不用模型）；只改文字时 `python -I -B p7/cue_split.py --md-only` 从 `cue_split.json` 重写本文件。")
    open(path, "w").write("\n".join(md) + "\n")


def main_rows(R):
    """the main conclusions of F1 / F2 / table A: (label, f(scale) -> (all, nocue, cue, cue - nocue, pct))"""
    out = []
    for r, lab in (("distribute_three", "dist3：自己 − 其他最高"), ("constant", "constant：自己 − 其他最高"),
                   ("progression", "progression（混合 d）：自己 − 其他最高")):
        for t, unit, nm in (("acc_vs_best", True, "准确率"), ("lgt_vs_best", False, "logit 差")):
            out.append((f"{lab}，{nm}", (lambda s, r=r, t=t, unit=unit: (
                R["F1"][s][r]["sub"]["all"][t], R["F1"][s][r]["sub"]["nocue"][t], R["F1"][s][r]["sub"]["cue"][t],
                R["F1"][s][r]["diff"][t], unit))))
    for t, unit, nm in (("acc", True, "准确率"), ("lgt", False, "logit 差")):
        out.append((f"F2 同 d − 合并（α=3），{nm}", (lambda s, t=t, unit=unit: (
            R["F2"][s]["3"]["sub"]["all"][t], R["F2"][s]["3"]["sub"]["nocue"][t], R["F2"][s]["3"]["sub"]["cue"][t],
            R["F2"][s]["3"]["diff"][t], unit))))
    out.append(("F2 → +k：k 相同 − k 不同（α=3），准确率", (lambda s: (
        R["plus"][s]["3"]["sub"]["all"]["acc"], R["plus"][s]["3"]["sub"]["nocue"]["acc"], None, None, True))))
    for lab in ("greyed prog vs random", "greyed dist3 vs random", "K2 swap vs swap_const", "K2 swap vs swap_rand", "K2 vs K0 swap a=0.5"):
        nm = f"表 A：{TAN[lab][0]} − {TAN[lab][1]}"
        out.append((nm, (lambda s, lab=lab: tuple(_ta(R, s, lab)) + (True,))))
    return out


def _ta(R, s, lab):
    res = []
    for sub in ("all", "nocue", "cue"):
        x = next(y for y in R["A"][s]["sub"][sub]["tests"] if y["label"] == lab)
        n = x["a"][1]
        res.append({"n": n, "m": (x["a"][0] - x["b"][0]) / n, "lo": None, "hi": None, "p": x["p"], "p_holm": x["p_holm"],
                    "a": x["a"], "b": x["b"]} if n else None)
    res.append(R["A"][s]["diff"][lab])
    return res


def summary_lines(R):
    """The summary at the top of the md. Every number comes from R; the qualitative statements are checked against the
    numbers first (STOP if they no longer hold, so the text cannot drift from the tables)."""
    S = SIZES
    F1, F2, PL, A = R["F1"], R["F2"], R["plus"], R["A"]
    sl = lambda xs: " / ".join(xs)
    ph = lambda t: t.get("p_holm", t["p"])
    pe = lambda p: "p < 0.001" if p < 1e-3 else f"p = {p:.3f}"
    mi = lambda x: x.replace("-", "−")
    pc0 = lambda k, n: f"{100 * k / n:.0f}%"                  # percentages as 100 k / n, rounded like the tables
    fdm = lambda t, pct=True: mi(fd(t, pct))
    pl = lambda xs: " / ".join(fp(x["p"]) for x in xs)
    f1 = lambda s_, r, sub, t="acc_vs_best": F1[s_][r]["sub"][sub][t]
    f2 = lambda s_, sub, t="acc", a="3": F2[s_][a]["sub"][sub][t]
    share = lambda d: 100 * d["cue"]["n"] / d["all"]["n"] if d["cue"] else 0.0
    rate = lambda v: 100 * v[0] / v[1]

    def pp(x):                                                # signed percentage points of a difference of proportions
        v = f"{100 * x:+.0f}"
        return "0" if v in ("+0", "-0") else mi(v)

    def span(xs):                                             # xs in percent
        lo, hi = f"{min(xs):.0f}", f"{max(xs):.0f}"
        return f"{lo}%" if lo == hi else f"{lo}–{hi}%"

    def need(c, what):
        if not c:
            raise SystemExit(f"STOP: the summary text no longer matches the numbers ({what}); rewrite summary_lines")

    lost = [(s_, r) for s_ in S for r in RULES if ph(f1(s_, r, "all")) < .05 <= ph(f1(s_, r, "nocue"))] + \
           [(s_, "F2") for s_ in S if ph(f2(s_, "all")) < .05 <= ph(f2(s_, "nocue"))]
    gained = [(s_, r) for s_ in S for r in RULES if ph(f1(s_, r, "nocue")) < .05 <= ph(f1(s_, r, "all"))] + \
             [(s_, "F2") for s_ in S if ph(f2(s_, "nocue")) < .05 <= ph(f2(s_, "all"))]
    need(sorted(lost) == [("32B", "progression"), ("3B", "F2")] and not gained, f"significance changes {lost} {gained}")
    need(all(ph(f1(s_, r, "nocue", "lgt_vs_best")) < .05 for s_ in S for r in RULES), "F1 logit")
    need(all(ph(f2(s_, "nocue", "lgt")) < 1e-3 for s_ in S) and ph(f1("32B", "progression", "nocue", "lgt_vs_best")) < 1e-3, "logit p")
    need(all(PL[s_][a]["n_cue_x"] == 0 for s_ in S for a in ("3", "1")), "+k cue items")
    TA4 = ("greyed prog vs random", "K2 swap vs swap_const", "K2 swap vs swap_rand", "greyed dist3 vs random")
    ta = lambda s_, sub, lab: next(x for x in A[s_]["sub"][sub]["tests"] if x["label"] == lab)
    need(all(ta(s_, "nocue", lab)["p_holm"] < 1e-3 for s_ in S for lab in TA4), "table A controls")
    need(all(ta(s_, "nocue", "K2 vs K0 swap a=0.5")["p_holm"] >= .05 for s_ in S), "table A K2 vs K0")
    need(all(f2(s_, "nocue")["m"] < f2(s_, "all")["m"] for s_ in S), "F2 alpha 3 shrinks")
    need(all(f2(s_, "nocue", a="1")["m"] >= f2(s_, "all", a="1")["m"] for s_ in S), "F2 alpha 1 does not shrink")
    need(all(f1(s_, "constant", "nocue")["m"] > f1(s_, "constant", "all")["m"] for s_ in ("7B", "14B")), "constant grows")
    need(all(F2[s_]["3"]["diff"]["none"]["p"] >= .05 for s_ in S), "v2 no-vector difference")
    need(all(ta(s_, "cue", "greyed dist3 vs random")["a"][0] == ta(s_, "cue", "greyed dist3 vs random")["a"][1] for s_ in S),
         "cue transplant items all follow +dist3")
    need(all(F2[s_]["3"]["diff"]["acc"]["m"] > 0 for s_ in S), "F2 cue items have the larger accuracy gap")
    mx = max(abs(rate(x[k]) - rate(y[k])) for s_ in S
             for x, y in zip(A[s_]["sub"]["all"]["tests"], A[s_]["sub"]["nocue"]["tests"]) for k in ("a", "b"))
    chg = lambda g: sl([pp(g(s_, "nocue")["m"] - g(s_, "all")["m"]) for s_ in S])
    shr = lambda xs: span(xs)
    base = [100 * F1[s_][r]["copy"]["none"]["base"] for s_ in S for r in ("constant", "progression")] + \
           [100 * F2[s_]["3"]["copy"]["none"]["base"] for s_ in S]
    d3c = F1["3B"]["distribute_three"]["copy"]
    lg_nc = [mi(f"{f2(s_, 'nocue', 'lgt')['m']:+.2f}") for s_ in S]            # F2 alpha 3 logit difference
    lg_all = [mi(f"{f2(s_, 'all', 'lgt')['m']:+.2f}") for s_ in S]
    lg_chg = [mi(f"{f2(s_, 'nocue', 'lgt')['m'] - f2(s_, 'all', 'lgt')['m']:+.2f}") for s_ in S]
    L = ["## 要点\n"]
    L.append(f"1. 去掉线索行以后，F1、F2 和表 A 的结论方向都没有变。按 Holm 校正后的 p，有两处从显著变成不显著，都是准确率差："
             f"F2 里 3B 按 d 的向量对合并向量（α=3）{fdm(f2('3B', 'nocue'))}，{pe(ph(f2('3B', 'nocue')))}"
             f"（全部题 {fdm(f2('3B', 'all'))}）；32B 混合 d 的 progression 向量对其他最高 {fdm(f1('32B', 'progression', 'nocue'))}，"
             f"{pe(ph(f1('32B', 'progression', 'nocue')))}（全部题 {fdm(f1('32B', 'progression', 'all'))}，"
             f"{pe(ph(f1('32B', 'progression', 'all')))}）。这两处的 logit 差在无线索行的题上仍然显著（"
             f"{fdm(f2('3B', 'nocue', 'lgt'), False)} nats，{pe(ph(f2('3B', 'nocue', 'lgt')))}；"
             f"{fdm(f1('32B', 'progression', 'nocue', 'lgt_vs_best'), False)} nats，{pe(ph(f1('32B', 'progression', 'nocue', 'lgt_vs_best')))}）。"
             f"32B 的 constant 按准确率在全部题和无线索行的题上都测不出特异性（无线索行 {fdm(f1('32B', 'constant', 'nocue'))}，"
             f"{pe(ph(f1('32B', 'constant', 'nocue')))}），和原来一样。")
    L.append("2. 效应变了多少（无线索行减全部题，准确率差的百分点，3B / 7B / 14B / 32B；括号里是带线索行的题所占比例）：")
    L.append(f"   - F1 dist3（{shr([share(F1[s_]['distribute_three']['sub']) for s_ in S])}）："
             f"{chg(lambda s_, sub: f1(s_, 'distribute_three', sub))}；")
    L.append(f"   - F1 constant（{shr([share(F1[s_]['constant']['sub']) for s_ in S])}）："
             f"{chg(lambda s_, sub: f1(s_, 'constant', sub))}，没有线索行时更大（见第 4 条）；")
    L.append(f"   - F1 混合 d 的 progression（{shr([share(F1[s_]['progression']['sub']) for s_ in S])}）："
             f"{chg(lambda s_, sub: f1(s_, 'progression', sub))}；")
    L.append(f"   - F2 按 d − 合并，α=3（{shr([share(F2[s_]['3']['sub']) for s_ in S])}）：{chg(lambda s_, sub: f2(s_, sub))}，"
             f"无线索行的题只剩 {sl([str(f2(s_, 'nocue')['n']) for s_ in S])} 道；logit 差 {sl(lg_chg)} nats，基本不变；")
    L.append("   - F2 → +k（0%）：不变；")
    L.append(f"   - 表 A（{shr([100 * A[s_]['n_cue'] / A[s_]['sub']['all']['n'] for s_ in S])}）：每个比例最多变 {mx:.1f} 个百分点。")
    L.append(f"3. 模型会照抄线索行。不注入时，有线索行的题 top-1 就是线索格里那个错数字的：F1 constant "
             f"{sl([pc0(*F1[s_]['constant']['copy']['none']['copy']) for s_ in S])}，v1 progression "
             f"{sl([pc0(*F1[s_]['progression']['copy']['none']['copy']) for s_ in S])}，v2 progression "
             f"{sl([pc0(*F2[s_]['3']['copy']['none']['copy']) for s_ in S])}；同一道题别的上下文行的第三格只有 {span(base)}。"
             f"dist3 看不出照抄（{d3c['n_elig']} 题，{span([rate(F1[s_]['distribute_three']['copy']['none']['copy']) for s_ in S])}，"
             f"别的行 {span([100 * F1[s_]['distribute_three']['copy']['none']['base'] for s_ in S])}）。"
             f"v2 progression 不注入的准确率，有线索行的题 {sl([pc0(*f2(s_, 'cue', 'none')) for s_ in S])}，"
             f"无线索行 {sl([pc0(*f2(s_, 'nocue', 'none')) for s_ in S])}，方向和 P1 一样（P1 是 12–16% 对 26–51%），"
             f"单个规模都不显著（置换 p = {min(F2[s_]['3']['diff']['none']['p'] for s_ in S):.3f}–"
             f"{max(F2[s_]['3']['diff']['none']['p'] for s_ in S):.3f}）。")
    pool_c = [F2[s_]["3"]["copy"]["pooled"]["copy"] for s_ in S]
    own_c = [F2[s_]["3"]["copy"]["own"]["copy"] for s_ in S]
    dfa = [F2[s_]["3"]["diff"]["acc"] for s_ in S]
    L.append("4. 线索行压低的有时是对照，有时是向量自己，所以去掉以后效应有的变小、有的变大。")
    L.append(f"   - F2（α=3）里压低的是合并向量：有线索行的题上合并向量答对 {sl([pc0(*f2(s_, 'cue', 'pooled')) for s_ in S])}，"
             f"照抄线索 {sl([pc0(*x) for x in pool_c])}；按 d 的向量答对 {span([rate(f2(s_, 'cue', 'own')) for s_ in S])}，"
             f"照抄 {span([rate(x) for x in own_c])}。按 d − 合并的准确率差，有线索行的题比无线索行的大 "
             f"{sl([f"{100 * x['m']:.0f}" for x in dfa])} 个百分点（置换检验 p：{pl(dfa)}）。"
             f"无线索行的题上合并向量也到了 {sl([pc0(*f2(s_, 'nocue', 'pooled')) for s_ in S])}，按 d 的向量 "
             f"{span([rate(f2(s_, 'nocue', 'own')) for s_ in S])}，准确率差碰到上限；logit 差没有上限，无线索行 "
             f"{sl(lg_nc)}，全部题 {sl(lg_all)}。"
             f"α=1 时两种向量都不到顶，无线索行的准确率差 {sl([pp(f2(s_, 'nocue', a='1')['m']) for s_ in S])}，"
             f"不比全部题（{sl([pp(f2(s_, 'all', a='1')['m']) for s_ in S])}）小。")
    oc = [F1[s_]["constant"]["diff"]["own"] for s_ in S]
    L.append(f"   - F1 constant 里压低的是 constant 向量自己：它在有线索行的题上答对 {sl([pc0(*f1(s_, 'constant', 'cue', 'own')) for s_ in S])}，"
             f"无线索行 {sl([pc0(*f1(s_, 'constant', 'nocue', 'own')) for s_ in S])}"
             f"（7B、14B、32B 置换检验 p：{pl(oc[1:])}），"
             f"注入以后仍照抄线索的占 {sl([pc0(*F1[s_]['constant']['copy']['own']['copy']) for s_ in S])}。"
             f"所以 constant 的特异性在无线索行的题上更大。")
    L.append(f"5. +k（F2 右半）和表 A 不受影响。1920 道 +k 题里没有一道有 x = q 的示例行（q 和 6 个 x 是不放回抽的），"
             f"k 相同减 k 不同仍是 {sl([pp(PL[s_]['3']['sub']['all']['acc']['m']) for s_ in S])}。"
             f"移植题 K=2 提示带线索行的只有 {sl([str(A[s_]['n_cue']) for s_ in S])} 题，去掉以后四组“干预 − 对照”仍是 Holm p < 0.001，"
             f"完整 K=2 对 K=0（α=0.5）仍不显著（{sl([fp(ta(s_, 'nocue', 'K2 vs K0 swap a=0.5')['p_holm']) for s_ in S])}）；"
             f"带线索行的那几题上，置灰 +dist3 α=2 全部答 a。")
    L.append("6. 写报告时：dist3、constant（3B–14B）的特异性，+k 互换和表 A 照原样写；F2 按 d 对合并的准确率差（α=3）约七成题带线索行，"
             f"无线索行的题上是 {span([100 * f2(s_, 'nocue')['m'] for s_ in S]).replace('%', '')} 个百分点，同时给 logit 差（不受影响）；"
             f"32B 混合 d 的 progression 向量按准确率的特异性在无线索行的题上不显著，logit 差仍显著，和 F4 里按原测试集构成加权后 32B 区间含 0 一致。")
    return L


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--md-only" in sys.argv[1:]:
        out = args[0] if args else os.path.join(ROOT, "stats", "p7")
        R = json.load(open(os.path.join(out, "cue_split.json")))
        write_md(R, os.path.join(out, "cue_split.md"), summary_lines(R))
        log(f"wrote {os.path.join(out, 'cue_split.md')} from cue_split.json")
        return
    res = args[0] if len(args) > 0 else os.path.join(ROOT, "results")
    out = args[1] if len(args) > 1 else os.path.join(ROOT, "stats", "p7")
    flags = args[2] if len(args) > 2 else os.path.join(out, "cue_flags.csv")
    os.makedirs(out, exist_ok=True)
    R = compute(res, out, flags, os.path.join(ROOT, "stats", "stats.json"))
    json.dump(R, open(os.path.join(out, "cue_split.json"), "w"), indent=1, ensure_ascii=False)
    write_md(R, os.path.join(out, "cue_split.md"), summary_lines(R))
    for c in R["checks"]:
        log(f"check: {c}")
    log(f"wrote {out}/cue_split.md and cue_split.json")


if __name__ == "__main__":
    main()
