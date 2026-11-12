"""P7 mismatched_step (11/09): what does a progression vector with the wrong step do?

usage (from 02_rpm_rule_fv):  python p7/mismatched_step.py
reads   results/srvA_1108/Qwen2.5-{3B,7B,14B,32B}/stats_eval/items.csv.gz   (stats_eval.py held-out run on srvA, task v2)
writes  stats/p7/mismatched_step.md, stats/p7/mismatched_step.json
No model, no GPU. P1's balanced progression re-split (prog_resplit.py) is being re-run, so only stats_eval is used:
its held-out progression items are almost all d = +-1 (d = -2 / +2: 1 / 3 items per model).

(i)  +k items (targets plus:k): six context rows "[x] [y]" whose second cells are shuffled (corrupted), query "[q] [",
     answer q + k. Inject prog:d' for every d' (alpha 3 and 1). Cell (d', k) = P(top-1 digit = q + d') on the items
     with q + d' in 1..9 (diagonal d' = k: accuracy), next to no injection and random heads (mean of random0-2) on the
     same items. Off-diagonal cells also: sign right (top-1 digit on the d' side of q), |step| right
     (|top-1 - q| = |d'|), the task answer q + k; opposite-sign same-|d| cells also copy-the-query (top-1 = q).
     Per q (off-diagonal items): hit rate of q + d' and the digits output (fixed digit or shift?); items whose q + d'
     leaves 1..9: is the top-1 the first token of q + d' ("1" of 10 / 11, "0")?
(ii) progression items (targets prog:d): inject prog:d' (d' != d): P(top-1 = q1 + d') vs none / random, q1 = second
     cell of the query row; the right answer is q1 + d.
Conventions as stats_analysis.py section F: only items the model solves in full context; top-1 is over the whole
vocabulary and counts only if it is a digit token; paired differences over items with bootstrap 95% CI (2000
resamples) and the exact sign test on the per-item differences (= exact McNemar for 0/1 pairs). Holm within each
model over this script's family of sign tests against no injection (listed in the md); cells with fewer than 10 items
are described but not tested. random = mean over random0-2 of the per-item indicator (as F1's random column).
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # 02_rpm_rule_fv
SRVA = os.path.join(HERE, "results", "srvA_1108")
OUT = os.path.join(HERE, "stats", "p7")
SIZES = ["3B", "7B", "14B", "32B"]
DS = [-2, -1, 1, 2]
ALPHAS = [3.0, 1.0]
LPS = [f"lp{d}" for d in range(10)]
RND = ["random0", "random1", "random2"]
Z = 1.959963984540054
B = 2000
MIN_N = 10
rng = np.random.default_rng(0)
REL = {"same_sign_other_step": [(e, k) for e in DS for k in DS if e != k and np.sign(e) == np.sign(k)],
       "opposite_sign_same_step": [(e, k) for e in DS for k in DS if e == -k],
       "opposite_sign_other_step": [(e, k) for e in DS for k in DS if np.sign(e) != np.sign(k) and abs(e) != abs(k)]}
REL_ZH = {"same_sign_other_step": "同号、步长不同", "opposite_sign_same_step": "反号、步长相同", "opposite_sign_other_step": "反号、步长不同"}
OVER = [(1, 9), (2, 8), (2, 9), (-1, 1), (-2, 2), (-2, 1)]                   # (d', q) with q + d' outside 1..9


# ---------- helpers, same definitions as stats_analysis.py ----------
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


def boot_mean(x):
    x = np.asarray(x, float)
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def pair_acc(a, b):
    """Paired difference a - b over items: bootstrap 95% CI; exact sign test on the per-item differences."""
    dlt = np.asarray(a, float) - np.asarray(b, float)
    m, lo, hi = boot_mean(dlt)
    pos, neg = int((dlt > 0).sum()), int((dlt < 0).sum())
    p = stats.binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0
    return m, lo, hi, float(p)


def fmt_p(p):
    return "—" if p is None else "< 0.001" if p < 1e-3 else f"{p:.3f}"


def fmt_d(t):
    return f"{100 * t[0]:+.0f} [{100 * t[1]:+.0f}, {100 * t[2]:+.0f}]"


def pc(x):
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.0f}%"


def pn(x):
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.0f}"


def dig(v):
    return "非数字" if v < 0 else str(int(v))


# ---------- data ----------
def load(name):
    df = pd.read_csv(os.path.join(SRVA, f"Qwen2.5-{name}", "stats_eval", "items.csv.gz"), dtype={"matrix": str})
    df = df[df.task == "v2"].copy()
    df["top"] = np.where(df.top_is_digit.astype(bool), df[LPS].to_numpy().argmax(1), -1)   # -1: top-1 token is not a digit
    return df


def tops(df, target, alpha):
    """top-1 digit as items x conditions, items solved in full context only (stats_analysis.item_table's filter)."""
    d = df[(df.target == target) & (df.alpha == alpha) & df.full_correct.astype(bool)]
    assert not d.duplicated(["item", "cond"]).any()
    T = d.pivot(index="item", columns="cond", values="top")
    assert not T.isna().any().any()
    return T.astype(int), d.groupby("item")[["matrix", "answer"]].first().reindex(T.index)


def arms(T, cond, f):
    """f(top-1) per item under `cond`, under no injection, and averaged over random0-2."""
    return (np.asarray(f(T[cond].to_numpy()), float), np.asarray(f(T["none"].to_numpy()), float),
            np.mean([np.asarray(f(T[r].to_numpy()), float) for r in RND], 0))


def metric(inj, none, rnd, fam=None):
    """Rates under the three arms; paired inj - none (bootstrap CI, sign test p if tested) and inj - random (CI)."""
    n = len(inj)
    e = {"n": n, "inj": float(inj.mean()) if n else None, "none": float(none.mean()) if n else None,
         "rand": float(rnd.mean()) if n else None, "p": None, "p_holm": None}
    if n:
        e["inj_ci"] = list(wilson(int(inj.sum()), n)[1:])
        m, lo, hi, p = pair_acc(inj, none)
        e["inj_minus_none"] = [m, lo, hi]
        e["inj_minus_rand"] = list(boot_mean(inj - rnd))
        if fam is not None and n >= MIN_N:
            e["p"] = p
            fam.append(e)
    return e


def slope(x, y):
    """OLS slope of y on x with a bootstrap 95% CI over items."""
    x, y = np.asarray(x, float), np.asarray(y, float)

    def s(xx, yy):
        xm, ym = xx.mean(-1, keepdims=True), yy.mean(-1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            return ((xx - xm) * (yy - ym)).sum(-1) / ((xx - xm) ** 2).sum(-1)
    idx = rng.integers(0, len(x), (B, len(x)))
    bs = s(x[idx], y[idx])
    return [float(s(x, y)), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]


def counts(t):
    v, c = np.unique(t, return_counts=True)
    return {dig(a): int(b) for a, b in sorted(zip(v, c), key=lambda z: -z[1])}


def mode(t):
    v, c = np.unique(t, return_counts=True)
    i = int(np.argmax(c))
    return int(v[i]), float(c[i] / len(t))


ref = json.load(open(os.path.join(HERE, "stats", "stats.json")))["heldout"]
R = {"meta": {
    "source": "results/srvA_1108/Qwen2.5-<size>/stats_eval/items.csv.gz (stats_eval.py, held-out, srvA 11/08), task v2",
    "not_used": "P1 balanced re-split (prog_resplit.py) is being re-run; stats_eval only",
    "filter": "items solved in full context (full_correct), as stats_analysis.item_table",
    "top1": "argmax over the whole vocabulary; counts only if it is a digit token (top_is_digit), else -1",
    "random": "mean over random0-2 of the per-item indicator; random vectors = prog:pooled head means at 10 random heads, "
              "injected at prog:pooled's layer, times the same alpha (prog_succ.py)",
    "tests": "paired inj - none: bootstrap 95% CI over items (2000 resamples, numpy default_rng(0)), exact two-sided "
             "sign test on per-item differences; Holm within model over the family below; cells with n < 10 not tested",
    "restriction": "cell (d', k) uses only items with q + d' in 1..9 (progression items: q1 + d' in 1..9)"}}
check = {}

R["meta"]["non_digit_top1"] = {}
for name in SIZES:
    df = load(name)
    used = df[df.full_correct.astype(bool) & (df.cond != "clean_full")]
    nd = used.assign(kind=used.target.str[:4]).groupby(["kind", "alpha", "cond"]).top.apply(lambda t: float((t < 0).mean()))
    R["meta"]["non_digit_top1"][name] = {"overall": float((used.top < 0).mean()),
                                         "nonzero": [{"items": k_[0], "alpha": k_[1], "cond": k_[2], "share": v} for k_, v in nd.items() if v > 0]}
    fam = {"hit_plus": [], "sign": [], "step": [], "copy": [], "hit_prog": []}
    M = {"plus": {}, "prog": {}}
    for a in ALPHAS:
        A = {"cells": {}, "relations": {}, "per_q": {}, "fixed_digit": {}, "overflow": {}}
        raw, coll = {}, {e: {"q": [], "k": [], "inj": [], "none": [], "rnd": [[] for _ in RND]} for e in DS}
        same, diff, nq, nt = [], [], [], []
        for k in DS:
            T, first = tops(df, f"plus:{k:+d}", a)
            q = first.matrix.str[0].astype(int).to_numpy()
            assert (first.matrix.str[1].astype(int).to_numpy() == q + k).all() and (first.answer.to_numpy() == q + k).all()
            nq.append(q), nt.append(T["none"].to_numpy())
            same.append(T[f"prog:{k:+d}"].to_numpy() == q + k)
            diff.append(np.mean([T[f"prog:{e:+d}"].to_numpy() == q + k for e in DS if e != k], 0))
            for e in DS:
                cond = f"prog:{e:+d}"
                m = (q + e >= 1) & (q + e <= 9)
                Tm, qm = T[m], q[m]
                c = {"vector": cond, "target": f"plus:{k:+d}", "n_all": int(len(q))}
                r = {"hit": arms(Tm, cond, lambda t: t == qm + e)}
                c["hit"] = metric(*r["hit"], fam=fam["hit_plus"])
                if e != k:
                    r["sign"] = arms(Tm, cond, lambda t: (t >= 0) & (np.sign(t - qm) == np.sign(e)))
                    r["step"] = arms(Tm, cond, lambda t: (t >= 0) & (np.abs(t - qm) == abs(e)))
                    r["answer"] = arms(Tm, cond, lambda t: t == qm + k)
                    r["copy"] = arms(Tm, cond, lambda t: t == qm)
                    c["sign"] = metric(*r["sign"], fam=fam["sign"])
                    c["step"] = metric(*r["step"], fam=fam["step"])
                    c["answer"] = metric(*r["answer"])
                    c["copy"] = metric(*r["copy"], fam=fam["copy"] if e == -k else None)
                    if e == -k:      # does the injected step win over copying the query?
                        c["hit_minus_copy_inj"] = list(boot_mean(r["hit"][0] - r["copy"][0]))
                    cc = coll[e]
                    cc["q"].append(q), cc["k"].append(np.full(len(q), k)), cc["inj"].append(T[cond].to_numpy())
                    cc["none"].append(T["none"].to_numpy())
                    for j, rr in enumerate(RND):
                        cc["rnd"][j].append(T[rr].to_numpy())
                A["cells"][f"{cond}->plus:{k:+d}"] = c
                raw[(e, k)] = r
        if a == 3.0:         # reproduces F2 of stats_tables.md ("k same" / "k different")
            check[name] = {"same": float(np.concatenate(same).mean()), "same_F2": ref[name]["v2"]["same"],
                           "diff": float(np.concatenate(diff).mean()), "diff_F2": ref[name]["v2"]["diff"]}
        nq, nt = np.concatenate(nq), np.concatenate(nt)      # no injection, all +k items, by q
        A["none_by_q"] = {str(qq): dict(zip(("mode", "share"), mode(nt[nq == qq])), n=int((nq == qq).sum())) for qq in range(1, 10)}
        # pooled by relation between d' and k (each item enters each relation once); descriptive, not tested
        for rel, cl in REL.items():
            A["relations"][rel] = {"cells": [f"prog:{e:+d}->plus:{k:+d}" for e, k in cl]}
            for mt in ("hit", "sign", "step", "answer", "copy"):
                A["relations"][rel][mt] = metric(*(np.concatenate([raw[c_][mt][i] for c_ in cl]) for i in range(3)))
        # per q, off-diagonal items (k != d'): which digits come out?
        for e in DS:
            cc = coll[e]
            Q, K_ = np.concatenate(cc["q"]), np.concatenate(cc["k"])
            TI, TN = np.concatenate(cc["inj"]), np.concatenate(cc["none"])
            TR = [np.concatenate(x) for x in cc["rnd"]]
            pq = {}
            for qq in range(1, 10):
                s = Q == qq
                tgt = qq + e
                inr = 1 <= tgt <= 9
                x = {"n": int(s.sum()), "target": tgt if inr else None}
                if s.sum():
                    x["hit"] = float((TI[s] == tgt).mean()) if inr else None
                    x["hit_none"] = float((TN[s] == tgt).mean()) if inr else None
                    x["mode"], x["mode_share"] = mode(TI[s])
                    x["mode_none"], x["mode_none_share"] = mode(TN[s])
                    x["outputs"], x["outputs_none"] = counts(TI[s]), counts(TN[s])
                pq[str(qq)] = x
            A["per_q"][f"prog:{e:+d}"] = pq
            inr = (Q + e >= 1) & (Q + e <= 9)
            ok_i, ok_n = inr & (TI >= 0), inr & (TN >= 0)
            md_, sh_ = mode(TI)
            mdn, shn = mode(TN)
            considered = [qq for qq in range(1, 10) if 1 <= qq + e <= 9 and pq[str(qq)]["n"] >= 5]
            A["fixed_digit"][f"prog:{e:+d}"] = {
                "n": int(len(Q)), "n_in_range": int(inr.sum()), "hit": float((TI[inr] == Q[inr] + e).mean()),
                "slope_inj": slope(Q[ok_i], TI[ok_i]), "slope_none": slope(Q[ok_n], TN[ok_n]),
                "mean_offset_inj": float((TI[ok_i] - Q[ok_i]).mean()),
                "mode": md_, "mode_share": sh_, "mode_share_where_not_target": float((TI[Q + e != md_] == md_).mean()),
                "mode_none": mdn, "mode_none_share": shn, "mode_none_share_where_not_target": float((TN[Q + e != mdn] == mdn).mean()),
                "q_mode_is_target": sum(pq[str(qq)]["mode"] == qq + e for qq in considered), "q_considered": len(considered)}
            for oe, oq in OVER:     # q + d' outside 1..9: first token of q + d' ("1" of 10 / 11, "0"; "-1" starts with a non-digit)
                if oe != e:
                    continue
                s = Q == oq
                v = oq + oe
                ft = 1 if v >= 10 else 0 if v == 0 else -1
                f = lambda t: t == ft
                A["overflow"][f"prog:{e:+d},q={oq}"] = {
                    "q_plus_d": v, "first_token": dig(ft), "k_values": sorted(set(int(z) for z in K_[s])),
                    **metric(f(TI[s]).astype(float), f(TN[s]).astype(float), np.mean([f(t[s]) for t in TR], 0)),
                    "mode": mode(TI[s])[0] if s.sum() else None, "outputs": counts(TI[s]) if s.sum() else {}}
        M["plus"][f"{a:g}"] = A
        # (ii) progression items: prog:d' on prog:d targets
        P = {"cells": {}, "matched": {}}
        for d in DS:
            T, first = tops(df, f"prog:{d:+d}", a)
            row3 = first.matrix.str.split("|").str[2]
            q0, q1 = row3.str[0].astype(int).to_numpy(), row3.str[1].astype(int).to_numpy()
            assert (q1 - q0 == d).all() and (first.answer.to_numpy() == q1 + d).all()
            P["matched"][f"prog:{d:+d}"] = metric(*arms(T, f"prog:{d:+d}", lambda t: t == q1 + d))
            for e in DS:
                if e == d:
                    continue
                cond = f"prog:{e:+d}"
                m = (q1 + e >= 1) & (q1 + e <= 9)
                Tm, q1m = T[m], q1[m]
                P["cells"][f"{cond}->prog:{d:+d}"] = {
                    "vector": cond, "target": f"prog:{d:+d}", "n_all": int(len(q1)), "target_is_q0": e == -d,
                    "hit": metric(*arms(Tm, cond, lambda t: t == q1m + e), fam=fam["hit_prog"]),
                    "answer": metric(*arms(Tm, cond, lambda t: t == q1m + d))}
        M["prog"][f"{a:g}"] = P
    allt = [e for v in fam.values() for e in v]
    for e, q in zip(allt, holm([e["p"] for e in allt])):
        e["p_holm"] = float(q)
    M["family"] = {k_: len(v) for k_, v in fam.items()}
    M["family_size"] = len(allt)
    R[name] = M
    print(name, "done; Holm family", M["family"], "=", len(allt), "tests", flush=True)

R["check_F2"] = check
for name, c in check.items():
    assert abs(c["same"] - c["same_F2"]) < 1e-9 and abs(c["diff"] - c["diff_F2"]) < 1e-9, (name, c)


# ---------- markdown ----------
def cell(name, a, e, k):
    return R[name]["plus"][f"{a:g}"]["cells"][f"prog:{e:+d}->plus:{k:+d}"]


def star(x):
    return "*" if x.get("p_holm") is not None and x["p_holm"] < 0.05 else ""


def tri(x):
    return f"{pc(x['inj'])} / {pc(x['none'])} / {pc(x['rand'])}"


def rng_txt(vals, pct=True):
    vals = [v for v in vals if v is not None]
    lo, hi = min(vals), max(vals)
    f = (lambda v: f"{100 * v:.0f}%") if pct else (lambda v: f"{v:.2f}")
    return f(lo) if f(lo) == f(hi) else f"{f(lo)}–{f(hi)}"


md = []
# ---- numbers quoted in the summary, all read back from R ----
BIG = ["3B", "7B", "14B"]
OPP = ["opposite_sign_same_step", "opposite_sign_other_step"]          # task answer q+k lies on the other side of q
OTH = ["same_sign_other_step", "opposite_sign_other_step"]             # task answer q+k has the other |step|


def rel3(n, rel, mt, arm, a=3.0):
    return R[n]["plus"][f"{a:g}"]["relations"][rel][mt][arm]


def sig(h):
    return h["p_holm"] is not None and h["p_holm"] < 0.05 and h["inj_minus_none"][0] > 0


def fd(n, e, a=3.0):
    return R[n]["plus"][f"{a:g}"]["fixed_digit"][f"prog:{e:+d}"]


hit_big = [rel3(n, r, "hit", "inj") for n in BIG for r in REL]
hit_32 = [rel3("32B", r, "hit", "inj") for r in REL]
hit_none = [rel3(n, r, "hit", "none") for n in SIZES for r in REL]
hit_rand = [rel3(n, r, "hit", "rand") for n in SIZES for r in REL]
hit1 = [rel3(n, r, "hit", "inj", 1.0) for n in SIZES for r in REL]
hit1_none = [rel3(n, r, "hit", "none", 1.0) for n in SIZES for r in REL]
n_sig3 = sum(sig(cell(n, 3.0, e, k)["hit"]) for n in SIZES for e in DS for k in DS if e != k)
n_sig1 = sum(sig(cell(n, 1.0, e, k)["hit"]) for n in SIZES for e in DS for k in DS if e != k)
sign_opp = [rel3(n, r, "sign", "inj") for n in SIZES for r in OPP]
sign_opp_none = [rel3(n, r, "sign", "none") for n in SIZES for r in OPP]
step_oth = [rel3(n, r, "step", "inj") for n in SIZES for r in OTH]
step_oth_none = [rel3(n, r, "step", "none") for n in SIZES for r in OTH]
step_gain = [rel3(n, r, "step", "inj") - rel3(n, r, "hit", "inj") for n in SIZES for r in OTH]
ans_32 = [rel3("32B", r, "answer", "inj") for r in REL]
ans_big = [rel3(n, r, "answer", "inj") for n in BIG for r in REL]
copy_c = [cell(n, a, e, -e)["copy"] for n in SIZES for a in ALPHAS for e in DS]
copy3 = [cell(n, 3.0, e, -e)["copy"] for n in SIZES for e in DS]
n_copy_sig = sum(c["p_holm"] < 0.05 for c in copy_c)
p2 = fd("3B", 2)
others = [fd(n, e) for n in SIZES for e in DS if not (n == "3B" and e == 2)]
none_share = [fd(n, e)["mode_none_share_where_not_target"] for n in SIZES for e in DS]
slopes_pm1 = [fd(n, e)["slope_inj"][0] for n in SIZES for e in (-1, 1)]
weak = [fd(n, -2) for n in ("3B", "7B", "32B")]
o10 = [R[n]["plus"]["3"]["overflow"]["prog:+1,q=9"] for n in BIG]
o10_32 = R["32B"]["plus"]["3"]["overflow"]["prog:+1,q=9"]
ii = [c for n in SIZES for c in R[n]["prog"]["3"]["cells"].values() if c["target"] in ("prog:-1", "prog:+1")]
ii_x = [c["hit"] for c in ii if not c["target_is_q0"]]
ii_q0 = [c["hit"] for c in ii if c["target_is_q0"]]
n_sig_ii = sum(sig(c["hit"]) for c in ii)
either = [cell(n, 3.0, e, -e)["hit"]["inj"] + cell(n, 3.0, e, -e)["answer"]["inj"] for n in SIZES for e in DS]   # same masked items
ii1_q0 = [c for n in SIZES for c in R[n]["prog"]["1"]["cells"].values() if c["target"] in ("prog:-1", "prog:+1") and c["target_is_q0"]]
ii1_up = sum(c["answer"]["inj_minus_none"][1] > 0 for c in ii1_q0)
nd_rows = R["meta"]["non_digit_top1"]
R["summary_numbers"] = {
    "alpha3_hit_3B_7B_14B": [min(hit_big), max(hit_big)], "alpha3_hit_32B": [min(hit_32), max(hit_32)],
    "alpha3_hit_none": [min(hit_none), max(hit_none)], "alpha3_hit_random": [min(hit_rand), max(hit_rand)],
    "alpha3_offdiag_cells_above_none_holm05": n_sig3, "alpha1_offdiag_cells_above_none_holm05": n_sig1,
    "alpha1_hit": [min(hit1), max(hit1)], "alpha1_hit_none": [min(hit1_none), max(hit1_none)],
    "alpha3_sign_right_opposite_sign": [min(sign_opp), max(sign_opp)], "alpha3_sign_right_opposite_sign_none": [min(sign_opp_none), max(sign_opp_none)],
    "alpha3_step_right_other_step": [min(step_oth), max(step_oth)], "alpha3_step_right_other_step_none": [min(step_oth_none), max(step_oth_none)],
    "alpha3_step_minus_hit_other_step": [min(step_gain), max(step_gain)],
    "alpha3_task_answer_32B": [min(ans_32), max(ans_32)], "alpha3_task_answer_3B_7B_14B": [min(ans_big), max(ans_big)],
    "alpha3_copy_inj_cells": [min(c["inj"] for c in copy3), max(c["inj"] for c in copy3)],
    "alpha3_copy_none_cells": [min(c["none"] for c in copy3), max(c["none"] for c in copy3)], "copy_tests_holm05": n_copy_sig,
    "alpha3_ii_hit_not_q0": [min(c["inj"] for c in ii_x), max(c["inj"] for c in ii_x)],
    "alpha3_ii_hit_not_q0_none": [min(c["none"] for c in ii_x), max(c["none"] for c in ii_x)],
    "alpha3_ii_hit_q0": [min(c["inj"] for c in ii_q0), max(c["inj"] for c in ii_q0)],
    "alpha3_ii_hit_q0_none": [min(c["none"] for c in ii_q0), max(c["none"] for c in ii_q0)], "alpha3_ii_cells_above_none_holm05": n_sig_ii,
    "alpha3_opposite_same_step_q_plus_d_or_q_plus_k": [min(either), max(either)],
    "alpha1_ii_q0_cells_answer_minus_none": [min(c["answer"]["inj_minus_none"][0] for c in ii1_q0), max(c["answer"]["inj_minus_none"][0] for c in ii1_q0)],
    "alpha1_ii_q0_cells_answer_ci_above_0": [ii1_up, len(ii1_q0)]}

md.append("# P7 错步长的 progression 向量（mismatched_step）\n")
md.append("生成：`python p7/mismatched_step.py`（在 `02_rpm_rule_fv` 下运行，只读 `results/srvA_1108/Qwen2.5-<规模>/stats_eval/items.csv.gz`）。数值在 `mismatched_step.json`。\n")
md.append("**小结**\n")
md.append(f"- α=3 时，在 +k 题上注入步长不对的 v_prog,d'（d' ≠ k），top-1 常常变成向量自己的步长 q+d'：按 d' 和 k 的三类关系合并，3B、7B、14B 是 {rng_txt(hit_big)}，32B 是 {rng_txt(hit_32)}；"
          f"同一批题不注入 {rng_txt(hit_none)}，随机头 {rng_txt(hit_rand)}。48 个非对角格里 {n_sig3} 个比不注入高（精确符号检验，Holm p < 0.05）。"
          f"α=1 时小得多：合并后 {rng_txt(hit1)}（不注入 {rng_txt(hit1_none)}），48 格里 {n_sig1} 格显著。")
md.append(f"- 没命中 q+d' 时多半是方向对、步长不对。反号的格（题目答案在 q 的另一侧）里，top-1 落在 q 的 d' 一侧 {rng_txt(sign_opp)}（不注入 {rng_txt(sign_opp_none)}）；"
          f"步长不同的格里，|top-1 − q| = |d'| 是 {rng_txt(step_oth)}（不注入 {rng_txt(step_oth_none)}），只比命中 q+d' 多 {100 * min(step_gain):.0f}–{100 * max(step_gain):.0f} 个百分点，镜像 q−d' 很少。"
          f"32B 注入后题目答案 q+k 还占 {rng_txt(ans_32)}（3B、7B、14B 是 {rng_txt(ans_big)}）。")
md.append(f"- 反号、步长相同（d' = −k，q+d' 和题目答案 q+k 关于 q 对称）的 4 格里，注入后几乎不输出查询数 q：α=3 时 {rng_txt([c['inj'] for c in copy3])}，不注入 {rng_txt([c['none'] for c in copy3])}；"
          f"两个 α 共 8 个检验，Holm 后 {n_copy_sig} 个显著。α=3 时 top-1 = q+d' 或 q+k 合计 {rng_txt(either)}，没有折中成抄 q。")
md.append(f"- 向量推的是“q 加 d'”，只有 3B 的 prog:+2（α=3）像在推固定数字：{pc(p2['mode_share'])} 的非对角题输出 {p2['mode']}，q+2 ≠ {p2['mode']} 的题上也有 {pc(p2['mode_share_where_not_target'])}，"
          f"top-1 对 q 的斜率 {p2['slope_inj'][0]:.2f} [{p2['slope_inj'][1]:.2f}, {p2['slope_inj'][2]:.2f}]。其余向量最常见的数字在 q+d' 不等于它的题上最多占 {pc(max(o['mode_share_where_not_target'] for o in others))}"
          f"（不注入 {rng_txt(none_share)}）；α=3 时 prog:±1 的斜率是 {rng_txt(slopes_pm1, False)}。q=9 注入 prog:+1 时，3B、7B、14B 有 {rng_txt([o['inj'] for o in o10])} 输出“1”（10 的第一个 token），"
          f"不注入 {rng_txt([o['none'] for o in o10])}；32B 是 {pc(o10_32['inj'])}（不注入 {pc(o10_32['none'])}）。3B、7B、32B 的 prog:-2 在 +k 题上弱：命中 {rng_txt([w['hit'] for w in weak])}，斜率 {rng_txt([w['slope_inj'][0] for w in weak], False)}。")
md.append(f"- progression 题只用 stats_eval 的留出题（P1 的按 d 平衡重划分在重跑，没有用），d=±2 每个规模只有 1 / 3 道，所以只看 d=±1。α=3 注入 d' ≠ d 的向量：d' ≠ −d 的格里 top-1 = q1+d' 是 {rng_txt([c['inj'] for c in ii_x])}"
          f"（不注入 {rng_txt([c['none'] for c in ii_x])}）；d' = −d 时 q1+d' 正好是查询行第一个数 q0，是 {rng_txt([c['inj'] for c in ii_q0])}（不注入 {rng_txt([c['none'] for c in ii_q0])}）；24 格里 {n_sig_ii} 格 Holm p < 0.05。"
          f"d' = −d 的格里，α=1 时正确答案 q1+d 反而比不注入多 {100 * R['summary_numbers']['alpha1_ii_q0_cells_answer_minus_none'][0]:.0f} 到 "
          f"{100 * R['summary_numbers']['alpha1_ii_q0_cells_answer_minus_none'][1]:.0f} 个百分点（{ii1_up} / {len(ii1_q0)} 格区间在 0 以上，只做描述；查询行 q0、q1 本身给出了 d 的符号）。\n")

md.append("## 数据和方法\n")
md.append("- 数据：`stats_eval.py` 在 srvA 上的留出重测（11/08），task v2，和 `stats_tables.md` F2 同一批题。**P1 的按 d 平衡重划分（`prog_resplit.py`）正在重跑，本文件只用 stats_eval。**"
          "所以 (ii) 里 d=±2 的 progression 题只有 1 / 3 道（每个规模），只列出来，不检验。")
ndz = [(n, x) for n in SIZES for x in nd_rows[n]["nonzero"]]
md.append("- 只用模型在完整上下文里答对的题（同 `stats_analysis.py` 的 `item_table`）。top-1 是整个词表上的 argmax，只有是数字 token 时才算某个数字。非数字的 top-1 极少："
          + ("；".join(f"{n} 的 {dict(plus='+k', prog='progression')[x['items']]} 题注入 {x['cond']}（α={x['alpha']:g}）时 {100 * x['share']:.1f}%" for n, x in ndz)
             + "，其余条件都是 0。" if ndz else "所有条件都是 0。"))
md.append("- +k 题：6 行 `[x] [y]` 的第二格打乱（corrupted），查询 `[q] [`，答案 q+k。格 (d', k) 只用 q+d' 在 1–9 的题；d' = k（对角线）就是准确率，n 是全部题。")
md.append("- 方向对：top-1 是数字，且在 q 的 d' 一侧（d'>0 时 top-1 > q）。步长对：top-1 是数字，且 |top-1 − q| = |d'|（包括 q+d' 和镜像 q−d'）。"
          "同号的格里题目答案 q+k 本身就算方向对，反号、步长相同的格里 q+k 本身就算步长对，所以这两处不注入的比例本来就高；"
          "有信息量的是反号格的方向对和步长不同格的步长对。")
md.append("- 随机头：random0–2 三个向量（prog:pooled 的头均值、随机 10 个头，在 prog:pooled 的层注入，乘同样的 α）逐题取平均，和 F1 的随机头一栏同一算法。")
md.append("- 检验：逐题配对，差值的区间是对题目 bootstrap 2000 次；p 是逐题差值的精确符号检验（0/1 时就是精确 McNemar），只和不注入比。"
          f"每个模型内部一起做 Holm 校正，家族是本文件对不注入的全部检验，每个模型 {R['3B']['family_size']} 个（两个 α 各算一次）：(i) 16 格的 top-1 = q+d' 共 32 个，"
          "12 个非对角格的方向对和步长对共 48 个，4 个反号同步长格的抄 q 共 8 个；(ii) d=±1 的 6 格的 top-1 = q1+d' 共 12 个。n < 10 的格不检验。"
          "按关系合并的表、按 q 拆开的表、越界表只做描述（区间，不给 p）。")
md.append("- 核对：α=3 时对角线合并 = F2 的“k 相同”，非对角每题三个向量平均 = F2 的“k 不同”，四个规模逐位一致（"
          + "；".join(f"{n} {100 * c['same']:.1f}% / {100 * c['diff']:.1f}%" for n, c in check.items()) + "）。\n")

for a in ALPHAS:
    md.append(f"## (i-{'a' if a == 3 else 'b'}) +k 题上的 4×4 表，α={a:g}\n")
    md.append("行是注入的向量 prog:d'，列是题目的 k。格内：top-1 = q+d' 的比例（括号里依次是同一批题上不注入、随机头的比例；题数）。"
              "d' = k 的格就是准确率。* 表示对不注入的精确符号检验 Holm 校正后 p < 0.05。\n")
    md.append("| 规模 | 注入 \\ 题目 | k=-2 | k=-1 | k=+1 | k=+2 |")
    md.append("|---|---|---|---|---|---|")
    for name in SIZES:
        for e in DS:
            cs = []
            for k in DS:
                h = cell(name, a, e, k)["hit"]
                cs.append(f"{pc(h['inj'])}（{pn(h['none'])} / {pn(h['rand'])}；{h['n']}）{star(h)}")
            md.append(f"| {name} | prog:{e:+d} | " + " | ".join(cs) + " |")
    md.append("")

for a in ALPHAS:
    md.append(f"## (i-c) 非对角格按 d' 和 k 的关系合并，α={a:g}\n")
    md.append("每道 +k 题在每类关系里正好出现一次（k 固定时，三类关系各对应一个 d'）。每格是 注入 / 不注入 / 随机头；差是注入 − 不注入（百分点）[95% 区间]。只做描述，不进 Holm 家族。"
              "“同号、步长不同”的方向对和“反号、步长相同”的步长对把题目答案 q+k 也算在内（见“数据和方法”）。\n")
    md.append("| 规模 | 关系 | n | top-1 = q+d' | 差 | 方向对 | 差 | 步长对 | 差 | top-1 = q+k（题目答案） | top-1 = q（抄查询） |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for name in SIZES:
        for rel in REL:
            x = R[name]["plus"][f"{a:g}"]["relations"][rel]
            md.append(f"| {name} | {REL_ZH[rel]} | {x['hit']['n']} | {tri(x['hit'])} | {fmt_d(x['hit']['inj_minus_none'])} | {tri(x['sign'])} | {fmt_d(x['sign']['inj_minus_none'])} | "
                      f"{tri(x['step'])} | {fmt_d(x['step']['inj_minus_none'])} | {tri(x['answer'])} | {tri(x['copy'])} |")
    md.append("")

for a in ALPHAS:
    md.append(f"## (i-d) 非对角格逐格，α={a:g}\n")
    md.append("每格是 注入 / 不注入 / 随机头。p 是对不注入的精确符号检验，Holm 校正后（家族见上）。d' 和 k 同号时方向对、d' = −k 时步长对把题目答案 q+k 也算在内。\n")
    md.append("| 规模 | 注入 | 题目 | n | top-1 = q+d' | 注入 − 不注入 [95% 区间] | p | 方向对 | p | 步长对 | p | top-1 = q+k（题目答案） |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name in SIZES:
        for e in DS:
            for k in DS:
                if e == k:
                    continue
                c = cell(name, a, e, k)
                md.append(f"| {name} | prog:{e:+d} | plus:{k:+d} | {c['hit']['n']} | {tri(c['hit'])} | {fmt_d(c['hit']['inj_minus_none'])} | {fmt_p(c['hit']['p_holm'])} | "
                          f"{tri(c['sign'])} | {fmt_p(c['sign']['p_holm'])} | {tri(c['step'])} | {fmt_p(c['step']['p_holm'])} | {tri(c['answer'])} |")
    md.append("")

md.append("## (i-e) 反号、步长相同的格：和“抄查询数 q”比\n")
md.append("向量的步长是 d' = −k，题目答案 q+k 和 q+d' 关于 q 对称。如果向量和上下文里残留的 k 互相抵消，应该看到 top-1 = q 变多。"
          "每格是 注入 / 不注入 / 随机头。“抄 q 的差”是注入 − 不注入，p 是 Holm 校正后的精确符号检验；最后一列是注入时 top-1 = q+d' 减 top-1 = q 的逐题差。\n")
md.append("| 规模 | α | 注入 | 题目 | n | top-1 = q+d' | top-1 = q（抄查询） | 抄 q 的差 [95% 区间] | p | top-1 = q+k（题目答案） | 注入时 q+d' − q [95% 区间] |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|")
for name in SIZES:
    for a in ALPHAS:
        for e in DS:
            c = cell(name, a, e, -e)
            md.append(f"| {name} | {a:g} | prog:{e:+d} | plus:{-e:+d} | {c['hit']['n']} | {tri(c['hit'])} | {tri(c['copy'])} | {fmt_d(c['copy']['inj_minus_none'])} | "
                      f"{fmt_p(c['copy']['p_holm'])} | {tri(c['answer'])} | {fmt_d(c['hit_minus_copy_inj'])} |")
md.append("")

md.append("## (i-f) 按 q 拆开：向量推的是 q+d' 还是一个固定数字（非对角题，α=3）\n")
nqs = [x["n"] for n in SIZES for v in R[n]["plus"]["3"]["per_q"].values() for x in v.values()]
md.append("每个向量只用 k ≠ d' 的 +k 题（三个 k 合并）。格内：top-1 = q+d' 的比例 / 最常见的 top-1（占比）；q+d' 超出 1–9 的格写“越界”，只给最常见的 top-1。"
          f"“不注入”一栏是同一个 q 的全部 +k 题（占比；题数）。每格题数 {min(nqs)}–{max(nqs)}，逐格题数和全部输出的计数在 json 的 `per_q`。\n")
for name in SIZES:
    md.append(f"**{name}**\n")
    md.append("| q | 不注入：最常见 | prog:-2 | prog:-1 | prog:+1 | prog:+2 |")
    md.append("|---|---|---|---|---|---|")
    pq_all = R[name]["plus"]["3"]["per_q"]
    for qq in range(1, 10):
        nb = R[name]["plus"]["3"]["none_by_q"][str(qq)]
        cs = []
        for e in DS:
            x = pq_all[f"prog:{e:+d}"][str(qq)]
            if not x["n"]:
                cs.append("—")
                continue
            hit = f"{pc(x['hit'])} / " if x["target"] is not None else "越界 / "
            cs.append(f"{hit}{dig(x['mode'])}（{pc(x['mode_share'])}）")
        md.append(f"| {qq} | {dig(nb['mode'])}（{pc(nb['share'])}；{nb['n']}） | " + " | ".join(cs) + " |")
    md.append("")

md.append("### 汇总：斜率和最常见的数字\n")
md.append("斜率是 top-1 对 q 的最小二乘斜率（只用 q+d' 在 1–9、top-1 是数字的非对角题，bootstrap 95% 区间）：纯粹的“q 加 d'”是 1，固定数字是 0。"
          "“最常见的数字”在全部非对角题上数；“在别的 q 上”是去掉 q+d' 正好等于这个数字的题后，它还占多少，用来区分“推固定数字”和“q+d' 恰好是它”。"
          "“众数 = q+d'”数的是 q+d' 在 1–9、题数 ≥ 5 的 q。\n")
md.append("| 规模 | α | 注入 | n | top-1 = q+d' | 斜率：注入 [95% 区间] | 斜率：不注入 | 平均偏移 top-1 − q | 最常见的数字（占比；在别的 q 上） | 不注入最常见（占比；在别的 q 上） | 众数 = q+d' 的 q |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|")
for name in SIZES:
    for a in ALPHAS:
        for e in DS:
            x = R[name]["plus"][f"{a:g}"]["fixed_digit"][f"prog:{e:+d}"]
            md.append(f"| {name} | {a:g} | prog:{e:+d} | {x['n']} | {pc(x['hit'])} | {x['slope_inj'][0]:.2f} [{x['slope_inj'][1]:.2f}, {x['slope_inj'][2]:.2f}] | "
                      f"{x['slope_none'][0]:.2f} [{x['slope_none'][1]:.2f}, {x['slope_none'][2]:.2f}] | {x['mean_offset_inj']:+.2f} | "
                      f"{dig(x['mode'])}（{pc(x['mode_share'])}；{pc(x['mode_share_where_not_target'])}） | {dig(x['mode_none'])}（{pc(x['mode_none_share'])}；{pc(x['mode_none_share_where_not_target'])}） | "
                      f"{x['q_mode_is_target']} / {x['q_considered']} |")
md.append("")

for a in ALPHAS:
    md.append(f"## (i-g) q+d' 超出 1–9 的题：输出 q+d' 的第一个 token 吗？α={a:g}\n")
    md.append("这些题不进上面的 4×4 表。q+d' = 10 / 11 时第一个 token 是“1”，= 0 时是“0”，= −1 时是“-”（只能看 top-1 是不是非数字）。"
              "格内：注入 / 不注入 / 随机头（题数；注入时最常见的 top-1）。只做描述。\n")
    md.append("| 规模 | prog:+1，q=9（10） | prog:+2，q=8（10） | prog:+2，q=9（11） | prog:-1，q=1（0） | prog:-2，q=2（0） | prog:-2，q=1（−1） |")
    md.append("|---|---|---|---|---|---|---|")
    for name in SIZES:
        ov = R[name]["plus"][f"{a:g}"]["overflow"]
        cs = []
        for oe, oq in OVER:
            x = ov[f"prog:{oe:+d},q={oq}"]
            cs.append(f"{tri(x)}（{x['n']}；{dig(x['mode']) if x['mode'] is not None else '—'}）" if x["n"] else "—")
        md.append(f"| {name} | " + " | ".join(cs) + " |")
    md.append("")

md.append("## (ii) progression 题：注入 d' ≠ d 的 v_prog,d'\n")
md.append("q1 是查询行的第二个数，正确答案是 q1+d，向量自己的步长给 q1+d'。只用 q1+d' 在 1–9 的题。"
          "d' = −d 时 q1+d' = q0（查询行第一个数），命中和“抄 q0”分不开。每格是 注入 / 不注入 / 随机头；p 是对不注入的精确符号检验，Holm 校正后。"
          "“正确答案的差”是注入 − 不注入 [95% 区间]，只做描述。最后一列是同一批题（不限 q1+d' 的范围）注入 d 对上的 prog:d 时的准确率，作参照。"
          "只用 stats_eval 的留出题（P1 的平衡重划分在重跑，本文件不用），d=±2 的题每个规模只有 1 / 3 道，放在下面的小表里，不检验。\n")
md.append("| 规模 | α | 题目 | 注入 | n | top-1 = q1+d' | 注入 − 不注入 [95% 区间] | p | top-1 = q1+d（正确答案） | 正确答案的差 | 备注 | 参照：注入 prog:d 的准确率 |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
for name in SIZES:
    for a in ALPHAS:
        P = R[name]["prog"][f"{a:g}"]
        for d in (-1, 1):
            mm = P["matched"][f"prog:{d:+d}"]
            for e in DS:
                if e == d:
                    continue
                c = P["cells"][f"prog:{e:+d}->prog:{d:+d}"]
                note = "q1+d' = q0" if c["target_is_q0"] else ("同号，两倍步长" if np.sign(e) == np.sign(d) else "反号，两倍步长")
                md.append(f"| {name} | {a:g} | prog:{d:+d} | prog:{e:+d} | {c['hit']['n']} | {tri(c['hit'])} | {fmt_d(c['hit']['inj_minus_none'])} | {fmt_p(c['hit']['p_holm'])} | "
                          f"{tri(c['answer'])} | {fmt_d(c['answer']['inj_minus_none'])} | {note} | {pc(mm['inj'])}（{mm['n']} 题） |")
md.append("")
md.append("d=±2 的题（每格是 top-1 = q1+d' 的题数 / 可算的题数，不注入时的同一个数在括号里；q1+d' 超出 1–9 的题不算）：\n")
md.append("| 规模 | α | prog:-2 的题：注入 prog:-1 | prog:+1 | prog:+2（q1+d' = q0） | prog:+2 的题：注入 prog:-2（q1+d' = q0） | prog:-1 | prog:+1 |")
md.append("|---|---|---|---|---|---|---|---|")
for name in SIZES:
    for a in ALPHAS:
        P = R[name]["prog"][f"{a:g}"]
        cs = []
        for d in (-2, 2):
            for e in DS:
                if e == d:
                    continue
                h = P["cells"][f"prog:{e:+d}->prog:{d:+d}"]["hit"]
                cs.append(f"{round(h['inj'] * h['n'])} / {h['n']}（{round(h['none'] * h['n'])}）" if h["n"] else "0 / 0")
        md.append(f"| {name} | {a:g} | " + " | ".join(cs) + " |")
md.append("")


text = "\n".join(md) + "\n"


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "mismatched_step.md"), "w").write(text)
json.dump(clean(R), open(os.path.join(OUT, "mismatched_step.json"), "w"), indent=1, ensure_ascii=False)
print(text)
