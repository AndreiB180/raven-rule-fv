"""Statistics for P1 (prog_resplit.py, 11/09): python stats_prog_resplit.py <results dir> <stats dir> [--runs a,b,...]

Reads results/srvA_1108/Qwen2.5-<size>/<run>/ for every run in --runs that exists (default: the first runs "prog_resplit"
with --v1_shots pool, the reruns "prog_resplit_ud" with --v1_shots uniform_d, and the 7B seed reruns
"prog_resplit_ud_s13/_s14"): items.csv.gz (standard test prompts), items_nc.csv.gz (the same test matrices with shots that
have no cue row, from prog_resplit.py --from_state --no_cue_shots, if present), meta.json, test_shots.json, split.json.
Writes <stats dir>/prog_resplit.md, prog_resplit.json and prog_resplit_table.tex (booktabs table for the report's
appendix).

Definitions (as stats_analysis.py section F): only items the model solves in full context; correct = top-1 token is the
answer digit; margin = log P(answer) - max log P(other digit) (nats). Query row [q0, q1], q1 = q0 + d, answer q1 + d;
"step 1 on" = q1 + sign(d) (the answer when |d| = 1, the step-1 continuation when |d| = 2), "step 1 back" = q1 - sign(d).
Cue row: a shot row whose first two cells equal the query row's (corruption only shuffles third cells, so its third cell
shows a wrong answer). Tests: paired accuracy differences with the exact sign test (= exact McNemar for 0/1 pairs), paired
margin / log P differences with the Wilcoxon signed-rank test, bootstrap 95% intervals over items (2000 resamples, fixed
seed per comparison). The 17 tests listed in table 9 are Holm-corrected within each model, run and test-prompt set;
every other p is uncorrected. Interaction (effect at |d| = 1 minus effect at |d| = 2) and other between-group
differences: unpaired permutation test (10000 relabellings) and a bootstrap interval resampling within each group.
Leakage flags for the original v1 vector: its progression train / valid prompts are replayed from rule_fv.py's seed
(no model); "query" = the test matrix was a train / valid query there, "prompt" = it appeared there as query or shot.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rpm_gen as G  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("out")
ap.add_argument("--runs", default="prog_resplit,prog_resplit_ud,prog_resplit_ud_s13,prog_resplit_ud_s14")
ap.add_argument("--md-only", dest="md_only", action="store_true",
                help="only re-embed <out>/prog_resplit_conclusion.md into the existing <out>/prog_resplit.md (no recomputation)")
args = ap.parse_args()
root, out = args.root, args.out
RUNS = args.runs.split(",")
SIZES = ["3B", "7B", "14B", "32B"]
B, NPERM = 2000, 10000
LPS = [f"lp{d}" for d in range(10)]
DS = [-2, -1, 1, 2]
RND = [f"random{j}" for j in range(3)]
if args.md_only:
    mdp, cp_ = os.path.join(args.out, "prog_resplit.md"), os.path.join(args.out, "prog_resplit_conclusion.md")
    old_md = open(mdp).read()
    head_end = old_md.index("\n\n", old_md.index("生成：")) + 2
    body_start = old_md.index("## 做法")
    open(mdp, "w").write(old_md[:head_end] + open(cp_).read().rstrip() + "\n\n" + old_md[body_start:])
    print(f"re-embedded {cp_} into {mdp}")
    sys.exit(0)
RUN_NOTE = {"prog_resplit": "pool", "prog_resplit_ud": "uniform_d", "prog_resplit_ud_s13": "uniform_d，seed 13",
            "prog_resplit_ud_s14": "uniform_d，seed 14"}
VAR_NOTE = {"std": "", "nc": "，无提示行示例"}
md = []
mstr = lambda m: "|".join("".join(map(str, r)) for r in m)
parse = lambda st: [list(map(int, r)) for r in st.split("|")]


# ---------- statistics ----------
def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj, run = np.empty_like(ps), 0.0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def fmt_p(p):
    if p < 1e-6:
        return f"{p:.0e}"
    return "< 0.001" if p < 1e-3 else f"{p:.3f}"


def boot_mean(x):
    """mean and bootstrap 95% interval; a fixed seed per call, so the same comparison gets the same interval in every table"""
    x = np.asarray(x, float)
    bs = x[np.random.default_rng(0).integers(0, len(x), (B, len(x)))].mean(axis=1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def pair_acc(a, b):
    dlt = np.asarray(a, float) - np.asarray(b, float)
    if len(dlt) == 0:
        return [np.nan, np.nan, np.nan, 1.0]
    m, lo, hi = boot_mean(dlt)
    pos, neg = int((dlt > 0).sum()), int((dlt < 0).sum())
    p = stats.binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0
    return [float(m), float(lo), float(hi), float(p)]


def pair_margin(a, b):
    dlt = np.asarray(a, float) - np.asarray(b, float)
    dlt = dlt[~np.isnan(dlt)]
    if len(dlt) == 0:
        return [np.nan, np.nan, np.nan, 1.0]
    m, lo, hi = boot_mean(dlt)
    p = stats.wilcoxon(dlt).pvalue if np.any(dlt != 0) else 1.0
    return [float(m), float(lo), float(hi), float(p)]


def perm_diff(a, b):
    """mean(a) - mean(b) for two independent groups: bootstrap interval within groups, permutation p (two-sided)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = a.mean() - b.mean()
    r = np.random.default_rng(1)
    bs = a[r.integers(0, len(a), (B, len(a)))].mean(axis=1) - b[r.integers(0, len(b), (B, len(b)))].mean(axis=1)
    x = np.concatenate([a, b])
    xs = x[np.argsort(r.random((NPERM, len(x))), axis=1)]               # NPERM random relabellings
    perm = xs[:, :len(a)].mean(axis=1) - xs[:, len(a):].mean(axis=1)
    p = ((np.abs(perm) >= abs(obs) - 1e-12).sum() + 1) / (NPERM + 1)
    return [float(obs), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(p)]


def fmt_d(t, pct=True):
    if t is None or np.isnan(t[0]):
        return "—"
    f = (lambda x: f"{100 * x:+.0f}") if pct else (lambda x: f"{x:+.2f}")
    return f"{f(t[0])} [{f(t[1])}, {f(t[2])}]"


def hdr(h):
    """table header plus a delimiter row with the same number of columns"""
    md.append(h)
    md.append("|" + "---|" * (h.count("|") - 1))


# ---------- original v1 extraction prompts (replayed, model-free) ----------
def orig_v1_prog(seed=0, n=(("train", 200), ("valid", 120), ("test", 200)), K=2):
    rng = random.Random(seed)
    ALL = G.RULES + ["copy"]
    new_item = lambda r: G.gen_copy_item(rng) if r == "copy" else G.gen_item(r, rng)
    shot = lambda r: G.gen_copy_item(rng)["matrix"] if r == "copy" else G.gen_matrix(r, rng)
    pool = {r: [shot(r) for _ in range(300)] for r in ALL}
    for r in ALL:
        q, s = set(), set()
        for split, m in n:
            for _ in range(m):
                it = new_item(r)
                shots = rng.sample(pool[r], K)
                for v in ("full", "corrupted", "zero"):
                    G.build_prompt(it, shots, v, rng)
                if split != "test":
                    q.add(mstr(it["matrix"]))
                    s.update(mstr(x) for x in shots)
        if r == "progression":
            return q, s


ORIG_Q, ORIG_S = orig_v1_prog()


# ---------- loading ----------
def load(name, run, var):
    d0 = os.path.join(root, f"Qwen2.5-{name}", run)
    f = os.path.join(d0, "items.csv.gz" if var == "std" else "items_nc.csv.gz")
    if not os.path.exists(f) or not os.path.exists(os.path.join(d0, "meta.json")):
        return None, None
    df = pd.read_csv(f, dtype={"matrix": str})
    lp, ans = df[LPS].to_numpy(), df.answer.to_numpy().astype(int)
    i = np.arange(len(df))
    oth = lp.copy()
    oth[i, ans] = -np.inf
    df["margin"] = lp[i, ans] - oth.max(1)
    df["correct"] = df.top_is_digit.astype(bool) & (lp.argmax(1) == ans)
    top = lp.argmax(1)
    q = df.matrix.str.split("|").str[2]
    q1 = q.str[1].astype(int).to_numpy()
    sg = np.sign(df.d.to_numpy())
    on, back = q1 + sg, q1 - sg
    df["lp_on"] = np.where((on >= 0) & (on <= 9), lp[i, np.clip(on, 0, 9)], np.nan)
    df["lp_back"] = np.where((back >= 0) & (back <= 9), lp[i, np.clip(back, 0, 9)], np.nan)
    df["top_on"] = (df.top_is_digit.astype(bool) & (top == on)).astype(float)
    df["top_pm1"] = (df.top_is_digit.astype(bool) & (np.abs(top - q1) == 1)).astype(float)
    df["orig_query"] = df.matrix.isin(ORIG_Q)
    df["orig_prompt"] = df.matrix.isin(ORIG_Q | ORIG_S)
    # cue row flag: in the file (newer runs), else from test_shots.json (same data, model-free)
    if "cue_row" not in df.columns:
        ts = os.path.join(d0, "test_shots.json")
        if var == "nc":
            df["cue_row"] = False
        elif os.path.exists(ts):
            T = json.load(open(ts))
            look = {("v1", "progression", n_): x for n_, x in enumerate(T["v1_test"]) if x}
            for d, lst in T["v2_test"].items():
                look.update({("v2", f"prog:{d}", n_): x for n_, x in enumerate(lst) if x})
            keys = list(zip(df.task, df.target, df.item))
            assert all(look[k][0] == m for k, m in zip(keys, df.matrix)), f"test_shots.json does not match {f}"
            df["cue_row"] = [bool(look[k][2]) for k in keys]
        else:
            df["cue_row"] = np.nan
    # test matrices whose first two rows, swapped, are a train / valid matrix of the split
    sp = json.load(open(os.path.join(d0, "split.json")))
    tv = {m for d in sp for s in ("train", "valid") for m in sp[d][s]}
    sw = df.matrix.str.split("|")
    df["swap_twin"] = (sw.str[1] + "|" + sw.str[0] + "|" + sw.str[2]).isin(tv)
    meta = json.load(open(os.path.join(d0, "meta.json")))
    ts = os.path.join(d0, "test_shots.json")
    if os.path.exists(ts):                       # v1-style shot mix of the standard test set; repeated shots per test set
        T = json.load(open(ts))
        meta = dict(meta, shot_share_ts=T.get("shot_absd2_share"))
        dup = {}
        for key_, lst in (("std", T["v1_test"] + [x for v_ in T["v2_test"].values() for x in v_]),
                          ("nc", T.get("v1_test_nc", []) + [x for v_ in T.get("v2_test_nc", {}).values() for x in v_])):
            rows_ = [x for x in lst if x]
            for g, cond in (("|d|=1", lambda m: abs(int(m[1]) - int(m[0])) == 1), ("|d|=2", lambda m: abs(int(m[1]) - int(m[0])) == 2)):
                sel = [x for x in rows_ if cond(x[0])]
                if sel:
                    dup[f"{key_}#{g}"] = [sum(x[1][0] == x[1][1] for x in sel), len(sel)]
        meta["dup_shots"] = dup
    if var == "nc" and os.path.exists(os.path.join(d0, "nc_meta.json")):
        meta = dict(meta, nc=json.load(open(os.path.join(d0, "nc_meta.json"))))
    return df, meta


FLAGS = ["d", "orig_query", "orig_prompt", "cue_row", "swap_twin"]


def table(df, task, alpha, value="correct"):
    d = df[(df.task == task) & (df.alpha == alpha) & df.full_correct.astype(bool)]
    idx = ["target", "item"]
    V = d.pivot_table(index=idx, columns="cond", values=value, aggfunc="first")
    meta = d.groupby(idx)[FLAGS].first()
    return (V.astype(float) if value in ("correct", "top_on", "top_pm1") else V), meta


def per_item(T, mt, shift=lambda d: d):
    """per item, the per-d vector prog:<shift(d)> (shift = identity: the vector whose d matches the item)"""
    return pd.Series([T.loc[i, f"prog:{shift(d):+d}"] for i, d in zip(T.index, mt.d.to_numpy())], index=T.index)


# ---------- analysis of one run and test-prompt set ----------
def analyse(df, meta):
    e = {"meta": {k: meta.get(k) for k in ("split_counts", "n_test_per_d", "best_layer", "frozen_layers", "orig_overlap",
                                            "elapsed_s", "v1_shot_absd2_share", "shot_share_ts", "dup_shots")}}
    e["meta"]["cie"], e["meta"]["seed"] = meta["args"]["cie"], meta["args"]["seed"]
    e["meta"]["v1_shots"] = meta["args"].get("v1_shots", "pool")
    # ---- T1: v1-style prompts, alpha 1
    C, mt = table(df, "v1", 1.0)
    M, _ = table(df, "v1", 1.0, "margin")
    dd = mt.d.to_numpy()
    a1 = np.abs(dd) == 1
    others = [c for c in C.columns if c in ("fv:constant", "fv:distribute_three", "fv:arithmetic", "ctrl:mean_of_rules")]
    bal = lambda col: np.mean([C[col][dd == d].mean() for d in DS])
    best = max(others, key=bal)
    rnd, rndm = C[RND].mean(axis=1), M[RND].mean(axis=1)
    own, ownm = C["fv:progression"], M["fv:progression"]
    matched, matchedm = per_item(C, mt), per_item(M, mt)
    t1 = {"n": int(len(C)), "n_by_d": {int(d): int((dd == d).sum()) for d in DS}, "best_other": best,
          "acc": {c: float(C[c].mean()) for c in C.columns}, "acc_by_absd": {}, "random": float(rnd.mean()),
          "matched_d": float(matched.mean()), "others": others}
    info = {}
    for lab, msk in (("1", a1), ("2", ~a1)):
        t1["acc_by_absd"][lab] = {"n": int(msk.sum()), "none": float(C["none"][msk].mean()), "own": float(own[msk].mean()),
                                  "best": float(C[best][msk].mean()), "random": float(rnd[msk].mean()),
                                  "best_in_stratum": max(others, key=lambda c: C[c][msk].mean()),
                                  "best_in_stratum_acc": float(max(C[c][msk].mean() for c in others)),
                                  "orig": float(C["fv:progression_orig"][msk].mean()), "matched_d": float(matched[msk].mean())}
        b_ = t1["acc_by_absd"][lab]["best_in_stratum"]
        info[f"T1 own-beststratum |d|={lab} acc"] = pair_acc(own[msk], C[b_][msk])
        info[f"T1 own-none |d|={lab} acc"] = pair_acc(own[msk], C["none"][msk])
        info[f"T1 own-random |d|={lab} acc"] = pair_acc(own[msk], rnd[msk])
    fam = {}
    fam["T1 own-best all acc"] = pair_acc(own, C[best]); fam["T1 own-best all lgt"] = pair_margin(ownm, M[best])
    fam["T1 own-best |d|=1 acc"] = pair_acc(own[a1], C[best][a1]); fam["T1 own-best |d|=1 lgt"] = pair_margin(ownm[a1], M[best][a1])
    fam["T1 own-best |d|=2 acc"] = pair_acc(own[~a1], C[best][~a1]); fam["T1 own-best |d|=2 lgt"] = pair_margin(ownm[~a1], M[best][~a1])
    fam["T1 own-random all acc"] = pair_acc(own, rnd); fam["T1 own-random all lgt"] = pair_margin(ownm, rndm)
    fam["T1 matched_d-own all acc"] = pair_acc(matched, own); fam["T1 matched_d-own all lgt"] = pair_margin(matchedm, ownm)
    pure = [c for c in others if c.startswith("fv:")]
    bp = max(pure, key=bal)
    info["T1 pure"] = {"best": bp, "acc": float(C[bp].mean()), "all": pair_acc(own, C[bp]), "pure": pure,
                       "1": pair_acc(own[a1], C[bp][a1]), "2": pair_acc(own[~a1], C[bp][~a1])}
    e["T1"] = t1
    # ---- per d (v1-style, alpha 1)
    e["per_d"] = {}
    for d in DS:
        k = dd == d
        e["per_d"][d] = {"n": int(k.sum()), "none": float(C["none"][k].mean()), "own": float(own[k].mean()),
                         "orig": float(C["fv:progression_orig"][k].mean()), "matched": float(matched[k].mean()),
                         "random": float(rnd[k].mean()), "best": float(C[best][k].mean()),
                         "own_none": pair_acc(own[k], C["none"][k]), "own_random": pair_acc(own[k], rnd[k]),
                         "own_best": pair_acc(own[k], C[best][k]), "m_own_none": pair_margin(ownm[k], M["none"][k]),
                         "matched_none": pair_acc(matched[k], C["none"][k]), "m_matched_none": pair_margin(matchedm[k], M["none"][k])}
    # ---- sign and step of the per-d vectors
    e["sign"] = {}
    for task, alpha in (("v1", 1.0), ("v2", 1.0), ("v2", 3.0)):
        Cs, mts = table(df, task, alpha)
        Ms, _ = table(df, task, alpha, "margin")
        ds_ = mts.d.to_numpy()
        o1, o2 = np.abs(ds_) == 1, np.abs(ds_) == 2
        right, opp = per_item(Cs, mts), per_item(Cs, mts, lambda d: -d)
        rightm, oppm = per_item(Ms, mts), per_item(Ms, mts, lambda d: -d)
        one = per_item(Cs, mts, lambda d: int(np.sign(d)))
        onem = per_item(Ms, mts, lambda d: int(np.sign(d)))
        e["sign"][f"{task}#{alpha}"] = {
            "n1": int(o1.sum()), "n2": int(o2.sum()),
            "right": float(right[o1].mean()), "opp": float(opp[o1].mean()), "none1": float(Cs["none"][o1].mean()),
            "right_opp": pair_acc(right[o1], opp[o1]), "m_right_opp": pair_margin(rightm[o1], oppm[o1]),
            "opp_none": pair_acc(opp[o1], Cs["none"][o1]),
            "two": float(right[o2].mean()), "one_same": float(one[o2].mean()), "none2": float(Cs["none"][o2].mean()),
            "two_one": pair_acc(right[o2], one[o2]), "m_two_one": pair_margin(rightm[o2], onem[o2]),
            "one_none2": pair_acc(one[o2], Cs["none"][o2])}
    # ---- step 1 on / back: where the vectors push the answer
    e["step"] = {}
    for task, alpha in (("v1", 1.0), ("v2", 1.0), ("v2", 3.0)):
        Lon, mts = table(df, task, alpha, "lp_on")
        Lbk, _ = table(df, task, alpha, "lp_back")
        Ton, _ = table(df, task, alpha, "top_on")
        Tpm, _ = table(df, task, alpha, "top_pm1")
        Mg, _ = table(df, task, alpha, "margin")
        ds_ = mts.d.to_numpy()
        conds = ["fv:progression", "prog:pooled", "matched", "random"] + (["fv:progression_orig"] if task == "v1" else [])
        for c in conds:
            if c == "matched":
                get = lambda T: per_item(T, mts)
            elif c == "random":
                get = lambda T: T[RND].mean(axis=1)
            else:
                get = lambda T, c=c: T[c]
            for grp, msk in (("|d|=1", np.abs(ds_) == 1), ("|d|=2", np.abs(ds_) == 2)) + tuple((f"d={d:+d}", ds_ == d) for d in DS):
                if msk.sum() == 0:
                    continue
                e["step"][f"{task}#{alpha}#{c}#{grp}"] = {
                    "n": int(msk.sum()),
                    "lp_on": pair_margin(get(Lon)[msk], Lon["none"][msk]), "lp_back": pair_margin(get(Lbk)[msk], Lbk["none"][msk]),
                    "top_on": pair_acc(get(Ton)[msk], Ton["none"][msk]), "top_pm1": pair_acc(get(Tpm)[msk], Tpm["none"][msk]),
                    "margin": pair_margin(get(Mg)[msk], Mg["none"][msk]),
                    "top_on_none": float(Ton["none"][msk].mean()), "top_on_vec": float(get(Ton)[msk].mean())}
    # ---- 11/09 review 2: does the vector favour the step on over the step back? (difference of the two log P changes)
    Lon1, mt1 = table(df, "v1", 1.0, "lp_on")
    Lbk1, _ = table(df, "v1", 1.0, "lp_back")
    Mg1, _ = table(df, "v1", 1.0, "margin")
    d1_ = mt1.d.to_numpy()
    grps = (("|d|=1", np.abs(d1_) == 1), ("|d|=2", np.abs(d1_) == 2)) + tuple((f"d={d:+d}", d1_ == d) for d in DS)
    e["dir"], e["msign"] = {}, {}
    for c in ("fv:progression", "fv:progression_orig"):
        don, dbk, dm = Lon1[c] - Lon1["none"], Lbk1[c] - Lbk1["none"], Mg1[c] - Mg1["none"]
        for grp, msk in grps:
            e["dir"][f"{c}#{grp}"] = {"n": int(msk.sum()), "on": float(don[msk].mean()), "back": float(dbk[msk].mean()),
                                      "on_minus_back": pair_margin(don[msk], dbk[msk])}
            x = dm[msk].to_numpy()
            pos, neg = int((x > 0).sum()), int((x < 0).sum())
            e["msign"][f"{c}#{grp}"] = {"n": int(msk.sum()), "mean": float(x.mean()), "pos": pos, "neg": neg,
                                        "p_sign": float(stats.binomtest(pos, pos + neg, 0.5).pvalue) if pos + neg else 1.0,
                                        "p_wilcoxon": float(stats.wilcoxon(x).pvalue) if np.any(x != 0) else 1.0}
    info["T1 matched-own |d|=1 acc"] = pair_acc(matched[a1], own[a1])
    info["T1 matched-own |d|=2 acc"] = pair_acc(matched[~a1], own[~a1])
    # ---- interaction: effect at |d| = 1 minus effect at |d| = 2 (v1-style alpha 1, mixed-d vector)
    e["inter"] = {}
    for lab, x in (("acc own-none", own - C["none"]), ("acc own-random", own - rnd),
                   ("margin own-none", ownm - M["none"]), ("margin own-random", ownm - rndm)):
        x = x.to_numpy()
        e["inter"][lab] = perm_diff(x[a1], x[~a1])
    # ---- original v1 mixed vector vs the new one and vs no vector, by |d| and leakage subset
    e["orig"] = {}
    for sub, smask in (("all", np.ones(len(C), bool)), ("not a query", ~mt.orig_query.to_numpy()),
                       ("not in prompts", ~mt.orig_prompt.to_numpy())):
        for lab, msk0 in (("|d|=1", a1), ("|d|=2", ~a1)):
            msk = msk0 & smask
            if msk.sum() < 5:
                e["orig"][f"{sub}#{lab}"] = {"n": int(msk.sum())}
                continue
            o, om = C["fv:progression_orig"], M["fv:progression_orig"]
            e["orig"][f"{sub}#{lab}"] = {
                "n": int(msk.sum()), "none": float(C["none"][msk].mean()), "orig": float(o[msk].mean()), "new": float(own[msk].mean()),
                "acc_orig_new": pair_acc(o[msk], own[msk]), "acc_orig_none": pair_acc(o[msk], C["none"][msk]),
                "acc_orig_best": pair_acc(o[msk], C[best][msk]), "acc_new_none": pair_acc(own[msk], C["none"][msk]),
                "m_orig_new": pair_margin(om[msk], ownm[msk]), "m_orig_none": pair_margin(om[msk], M["none"][msk]),
                "m_new_none": pair_margin(ownm[msk], M["none"][msk])}
    e["n_orig_flags"] = {lab: {"query": int(mt.orig_query.to_numpy()[msk].sum()), "prompt": int(mt.orig_prompt.to_numpy()[msk].sum()),
                               "n": int(msk.sum())} for lab, msk in (("|d|=1", a1), ("|d|=2", ~a1))}
    e["d2_matrices_fc"] = sorted(set(df[(df.task == "v1") & (df.d.abs() == 2) & df.full_correct.astype(bool)].matrix))
    # ---- swap twins: are test matrices whose first two rows, swapped, are a train / valid matrix easier?
    sw = mt.swap_twin.to_numpy().astype(bool)
    e["swap"] = {"n_twin": int(sw.sum()), "n_other": int((~sw).sum()),
                 "none": [float(C["none"][sw].mean()), float(C["none"][~sw].mean())],
                 "own": [float(own[sw].mean()), float(own[~sw].mean())],
                 "own_none_diff": perm_diff((own - C["none"])[sw], (own - C["none"])[~sw]) if sw.sum() and (~sw).sum() else None,
                 "none_diff": perm_diff(C["none"][sw], C["none"][~sw]) if sw.sum() and (~sw).sum() else None}
    # ---- T2: v2-style prompts
    t2 = {}
    for alpha in (3.0, 1.0):
        C2, mt2 = table(df, "v2", alpha)
        M2, _ = table(df, "v2", alpha, "margin")
        d2 = mt2.d.to_numpy()
        b1 = np.abs(d2) == 1
        own2, own2m = per_item(C2, mt2), per_item(M2, mt2)
        rnd2 = C2[RND].mean(axis=1)
        s_own_mixed = {lab: pair_acc(own2[msk], C2["fv:progression"][msk]) for lab, msk in (("1", b1), ("2", ~b1))}
        s = {"own_mixed_by_absd": s_own_mixed, "n": int(len(C2)), "n_by_d": {int(d): int((d2 == d).sum()) for d in DS}, "none": float(C2["none"].mean()),
             "own": float(own2.mean()), "pooled": float(C2["prog:pooled"].mean()), "mixed": float(C2["fv:progression"].mean()),
             "random": float(rnd2.mean()), "by_absd": {}}
        for lab, msk in (("1", b1), ("2", ~b1)):
            s["by_absd"][lab] = {"n": int(msk.sum()), "own": float(own2[msk].mean()), "pooled": float(C2["prog:pooled"][msk].mean()),
                                 "mixed": float(C2["fv:progression"][msk].mean()), "none": float(C2["none"][msk].mean())}
        if alpha == 3.0:
            fam["T2 own-pooled all acc"] = pair_acc(own2, C2["prog:pooled"]); fam["T2 own-pooled all lgt"] = pair_margin(own2m, M2["prog:pooled"])
            fam["T2 own-pooled |d|=1 acc"] = pair_acc(own2[b1], C2["prog:pooled"][b1])
            fam["T2 own-pooled |d|=2 acc"] = pair_acc(own2[~b1], C2["prog:pooled"][~b1])
            fam["T2 own-mixed all acc"] = pair_acc(own2, C2["fv:progression"]); fam["T2 own-mixed all lgt"] = pair_margin(own2m, M2["fv:progression"])
            fam["T2 mixed-random all acc"] = pair_acc(C2["fv:progression"], rnd2)
        else:
            info["T2 alpha1 own-pooled all acc"] = pair_acc(own2, C2["prog:pooled"])
            info["T2 alpha1 own-mixed all acc"] = pair_acc(own2, C2["fv:progression"])
            s["mixed_none_by_absd"] = {lab: pair_acc(C2["fv:progression"][msk], C2["none"][msk]) for lab, msk in (("1", b1), ("2", ~b1))}
            s["m_mixed_none_by_absd"] = {lab: pair_margin(M2["fv:progression"][msk], M2["none"][msk]) for lab, msk in (("1", b1), ("2", ~b1))}
        # split by cue row (standard prompts only; the no-cue set has none)
        cue = mt2.cue_row.to_numpy()
        s["cue"] = {}
        if not pd.isna(cue).any():
            cue = cue.astype(bool)
            for lab, cm in (("with", cue), ("without", ~cue)):
                if cm.sum() == 0:
                    continue
                s["cue"][lab] = {"n": int(cm.sum()), "n2": int((cm & ~b1).sum()), "none": float(C2["none"][cm].mean()),
                                 "own": float(own2[cm].mean()), "pooled": float(C2["prog:pooled"][cm].mean()),
                                 "mixed": float(C2["fv:progression"][cm].mean()),
                                 "own_pooled": pair_acc(own2[cm], C2["prog:pooled"][cm]),
                                 "own_pooled_2": pair_acc(own2[cm & ~b1], C2["prog:pooled"][cm & ~b1]),
                                 "own_mixed": pair_acc(own2[cm], C2["fv:progression"][cm]),
                                 "mixed_none": pair_acc(C2["fv:progression"][cm], C2["none"][cm]),
                                 "m_own_pooled": pair_margin(own2m[cm], M2["prog:pooled"][cm])}
            if "with" in s["cue"] and "without" in s["cue"]:
                s["cue"]["none_diff"] = perm_diff(C2["none"][cue], C2["none"][~cue])
        t2[str(alpha)] = s
    e["T2"] = t2
    # v1-style split by cue row
    cue1 = mt.cue_row.to_numpy()
    e["cue1"] = {}
    if not pd.isna(cue1).any():
        cue1 = cue1.astype(bool)
        for lab, cm in (("with", cue1), ("without", ~cue1)):
            if cm.sum():
                e["cue1"][lab] = {"n": int(cm.sum()), "none": float(C["none"][cm].mean()), "own": float(own[cm].mean()),
                                  "own_best": pair_acc(own[cm], C[best][cm]), "own_none": pair_acc(own[cm], C["none"][cm]),
                                  "own_best_2": pair_acc(own[cm & ~a1], C[best][cm & ~a1]), "n2": int((cm & ~a1).sum())}
    keys = list(fam)
    for k, q in zip(keys, holm([fam[k][3] for k in keys])):
        fam[k] = fam[k] + [float(q)]
    e["tests"], e["info"] = fam, info
    return e


R = {}
for name in SIZES:
    for run in RUNS:
        for var in ("std", "nc"):
            df, meta = load(name, run, var)
            if df is None:
                continue
            R.setdefault(name, {}).setdefault(run, {})[var] = analyse(df, meta)
            oo = meta.get("orig_overlap")
            if var == "std" and oo:      # self-check of the replay against prog_resplit.py's own count
                u = df[df.task == "v2"].drop_duplicates("matrix")
                print(f"{name} {run}: test matrices that were original v1 train/valid queries: replay {int(u.orig_query.sum())}, "
                      f"prog_resplit.py {oo['test_in_v1']}")
have = [(n, r, v) for n in SIZES for r in RUNS for v in ("std", "nc") if v in R.get(n, {}).get(r, {})]
have_std = [(n, r, v) for n, r, v in have if v == "std"]
lab = lambda n, r, v="std": f"{n} {RUN_NOTE.get(r, r)}{VAR_NOTE[v]}"
E = lambda n, r, v: R[n][r][v]

# ---------- the 11/08-09 held-out re-test (original vector), for table 8 ----------
F4 = {}
for name in SIZES:
    f = os.path.join(root, f"Qwen2.5-{name}", "stats_eval", "items.csv.gz")
    if not os.path.exists(f):
        continue
    q = pd.read_csv(f, dtype={"matrix": str})
    q = q[(q.task == "v1") & (q.target == "progression") & (q.alpha == 1.0)]
    lp, ans = q[LPS].to_numpy(), q.answer.to_numpy().astype(int)
    i = np.arange(len(q))
    oth = lp.copy()
    oth[i, ans] = -np.inf
    q = q.assign(margin=lp[i, ans] - oth.max(1), correct=q.top_is_digit.astype(bool) & (lp.argmax(1) == ans),
                 absd=q.matrix.map(lambda m: abs(int(m[1]) - int(m[0]))))
    mats_all = set(q[q.absd == 2].matrix)                     # every F4 d=+-2 test matrix, solved in full context or not
    q = q[q.full_correct.astype(bool) & (q.absd == 2)]
    Cq = q.pivot_table(index="item", columns="cond", values="correct", aggfunc="first").astype(float)
    Mq = q.pivot_table(index="item", columns="cond", values="margin", aggfunc="first")
    F4[name] = {"n": int(len(Cq)), "none": float(Cq["none"].mean()), "orig": float(Cq["fv:progression"].mean()),
                "acc": pair_acc(Cq["fv:progression"], Cq["none"]), "m": pair_margin(Mq["fv:progression"], Mq["none"]),
                "matrices": mats_all}

# ---------- markdown ----------
md.append("# P1：progression 按 d 分层、按矩阵互斥地重新划分（`prog_resplit.py`，11/09）\n")
md.append("生成：`python stats_prog_resplit.py results/srvA_1108 stats`。数据和向量在 srvA 上由 `prog_resplit.py` 生成，"
          "本地副本在 `results/srvA_1108/Qwen2.5-<规模>/<运行>/`（不含 `.pt`）。"
          "同目录的 `prog_resplit_table.tex` 是给报告附录的表（按 d 的向量对合并向量），由本脚本一起生成。\n")
cpath = os.path.join(out, "prog_resplit_conclusion.md")
if os.path.exists(cpath):
    md.append(open(cpath).read().rstrip() + "\n")
if have:
    n0, r0, v0 = have_std[0]
    sc = E(n0, r0, v0)["meta"]["split_counts"]
    md.append("## 做法\n")
    md.append("- 枚举全部 progression 矩阵（每行 [s, s+d, s+2d]，三行起点不同，用 `rpm_gen.py` 自己的检查过滤），每个 d 单独打乱后按矩阵切成 "
              "train / valid / test（20% / 15% / 65%），同一个矩阵只进一个划分：" +
              "；".join(f"d={d}：{v['train']} / {v['valid']} / {v['test']}" for d, v in sc.items()) +
              "。示例矩阵只从 train 的矩阵里抽，测试矩阵不出现在任何提取、选头、选层用的提示里（脚本里有断言）。冻结的其他规则向量的提取提示里没有 progression 矩阵。")
    md.append("- 题目（查询矩阵）在 train / valid 里按 d 轮流抽，所以四个 d 的题目各占四分之一。只用完整上下文答对的题算 head means，所以 head means 按 d（−2 / −1 / +1 / +2）的题数：3B `pool` 23 / 28 / 28 / 21，3B `uniform_d` 24 / 26 / 27 / 23，其他 8 个运行每个 d 24–26 题。"
              "**示例矩阵的构成按运行不同**：v1 风格提示（示例的 d 可以和题目不同）里，`pool` 运行（11/09 第一批，`prog_resplit/`）从 108 个 train 矩阵里均匀抽示例，"
              "|d|=2 只占 21–24%（种子 12：train 21.2%、valid 23.7%、test 22.5%）；`uniform_d` 运行（`prog_resplit_ud*/`）先均匀抽 d 再抽矩阵，|d|=2 约占一半，"
              "和 `rule_fv.py` 一致（它的示例来自 `gen_matrix`，d 均匀；种子 0 回放：train / valid 的示例 52% 是 |d|=2）。v2 风格提示里示例和题目同一个 d。")
    md.append("- `uniform_d` 运行抽示例时多用了随机数，所以它的 v2 风格 train / valid 题、d=±1 的 50 道测试矩阵都和 `pool` 运行不是同一批（测试矩阵都从同样的 136 个里抽）；"
              "d=±2 的 39 个测试矩阵全用，集合相同，示例不同。所以两种运行的按 d 向量、合并向量也各提取了一次。")
    md.append("- **提示行**：打乱只换第三格，所以如果某个示例里有一行前两格和题目那一行相同，它的第三格就是一个错答。标准测试题里 v1 风格约 23% 有这样一行，v2 风格约 72%。"
              "每道题标了有没有（`test_shots.json`），表 6、表 10 按它拆开。“无提示行示例”是同样的测试矩阵换一组避开这种行的示例（`prog_resplit.py --from_state --no_cue_shots`，向量不重提）。"
              "无提示行测试集的示例全部重新抽（另一个随机数流），所以它和标准测试集之间换的不只是提示行；而且 d=±2 的题能用的示例矩阵少，两个示例是同一个矩阵的题更多（表 11）。")
    md.append("- 注入层：新、旧两个混合 d 向量的注入层见下表。旧向量（`fv:progression_orig`，原 v1 提取，11/08 在 srvA 上重提，和 srv0 逐位相同）各规模的注入层是 3B 24、7B 16、14B 28、32B 1；"
              "选层都在各自的 valid 打乱题上做，只用完整上下文答对的题。")
    md.append("- 比较对象：其他规则的向量用原 v1 的（冻结）。7B 原来没有提取 arithmetic，所以 7B 的“各规则均值”只平均 3 个向量（新的 progression、constant、dist3），"
              "“只和其他规则比”只有 constant、dist3 两个候选。“其他最高”按四个 d 等权的准确率在测试题上挑，取最大，对“自己 − 其他”偏严。")
    md.append("- 检验：**所有比较和检验都只用模型在完整上下文里答对的题**（标准测试集和无提示行测试集各自按自己的完整提示判定）。逐题配对。准确率差用精确符号检验，logit 差 / log P 差用 Wilcoxon，区间是对题目 bootstrap 2000 次。每个模型、每个运行、每套测试提示的 17 个检验一起做 Holm 校正，"
              "全部列在表 9，正文各表里标“Holm p”的就是其中的；其他 p 都未校正。\n")
    hdr("| 规模 / 运行 | CIE | seed | 示例里 d=±2 的占比（train / valid / test） | 混合 d 向量的注入层：新（旧） | 选层用的 valid 题数 | 按 d 向量的注入层（−2 / −1 / +1 / +2） | 用时 |")
    for n, r, v in have_std:
        m_ = E(n, r, v)["meta"]
        bl = m_["best_layer"]
        sh = m_.get("v1_shot_absd2_share") or m_.get("shot_share_ts")
        shs = " / ".join(f"{100 * sh[s]:.1f}%" for s in ("train", "valid", "test")) if sh else "—"
        ls = os.path.join(root, f"Qwen2.5-{n}", r, "layer_sweep.csv")
        nva = int(pd.read_csv(ls).query("vector == 'fv:progression'").n.iloc[0]) if os.path.exists(ls) and "n" in pd.read_csv(ls).columns else "—"
        md.append(f"| {lab(n, r)} | {m_['cie']} | {m_['seed']} | {shs} | {bl['fv:progression']}（{m_['frozen_layers']['fv:progression_orig']}） | {nva} | "
                  + " / ".join(str(bl[f'prog:{d:+d}']) for d in DS) + f" | {m_['elapsed_s'] / 60:.0f} 分钟 |")
    md.append("")
    # ---- table 1
    md.append("## 表 1：混合 d 的 progression 向量的特异性（v1 风格提示，打乱上下文，α=1）\n")
    hdr("| 规模 / 运行 | n（d=−2/−1/+1/+2） | 不注入 | 自己 | 其他最高（是哪个） | 随机头 | 自己 − 其他最高：全部 | Holm p | logit 差 | Holm p | d=±1 | Holm p | d=±2 | Holm p | 自己 − 随机头 | Holm p |")
    for n, r, v in have:
        t1, T = E(n, r, v)["T1"], E(n, r, v)["tests"]
        nb = "/".join(str(t1["n_by_d"][d]) for d in DS)
        md.append(f"| {lab(n, r, v)} | {t1['n']}（{nb}） | {100 * t1['acc']['none']:.0f}% | {100 * t1['acc']['fv:progression']:.0f}% | "
                  f"{100 * t1['acc'][t1['best_other']]:.0f}%（{t1['best_other'].replace('fv:', '').replace('ctrl:', '')}） | {100 * t1['random']:.0f}% | "
                  f"{fmt_d(T['T1 own-best all acc'])} | {fmt_p(T['T1 own-best all acc'][4])} | {fmt_d(T['T1 own-best all lgt'], False)} | {fmt_p(T['T1 own-best all lgt'][4])} | "
                  f"{fmt_d(T['T1 own-best |d|=1 acc'])} | {fmt_p(T['T1 own-best |d|=1 acc'][4])} | {fmt_d(T['T1 own-best |d|=2 acc'])} | {fmt_p(T['T1 own-best |d|=2 acc'][4])} | "
                  f"{fmt_d(T['T1 own-random all acc'])} | {fmt_p(T['T1 own-random all acc'][4])} |")
    md.append("")
    md.append("按 |d| 拆开（p 未校正）：\n")
    hdr("| 规模 / 运行 | d | n | 不注入 | 自己 | 本层的其他最高（是哪个） | 自己 − 本层其他最高 | p | 随机头 | 自己 − 不注入 | p | 自己 − 随机头 | p | 按 d 向量（d 对上） |")
    for n, r, v in have:
        t1, I = E(n, r, v)["T1"], E(n, r, v)["info"]
        for L in ("1", "2"):
            s = t1["acc_by_absd"][L]
            x = I[f"T1 own-beststratum |d|={L} acc"]
            md.append(f"| {lab(n, r, v)} | ±{L} | {s['n']} | {100 * s['none']:.0f}% | {100 * s['own']:.0f}% | "
                      f"{100 * s['best_in_stratum_acc']:.0f}%（{s['best_in_stratum'].replace('fv:', '').replace('ctrl:', '')}） | {fmt_d(x)} | {fmt_p(x[3])} | "
                      f"{100 * s['random']:.0f}% | {fmt_d(I[f'T1 own-none |d|={L} acc'])} | {fmt_p(I[f'T1 own-none |d|={L} acc'][3])} | "
                      f"{fmt_d(I[f'T1 own-random |d|={L} acc'])} | {fmt_p(I[f'T1 own-random |d|={L} acc'][3])} | {100 * s['matched_d']:.0f}% |")
    md.append("")
    md.append("只和其他规则的向量比（不含“各规则均值”，均值里有新的 progression 向量本身），p 未校正：\n")
    hdr("| 规模 / 运行 | 候选 | 其他规则里最高（是哪个） | 自己 − 它：全部 | p | d=±1 | p | d=±2 | p |")
    for n, r, v in have:
        x = E(n, r, v)["info"]["T1 pure"]
        md.append(f"| {lab(n, r, v)} | {'、'.join(c.replace('fv:', '') for c in x['pure'])} | {100 * x['acc']:.0f}%（{x['best'].replace('fv:', '')}） | "
                  f"{fmt_d(x['all'])} | {fmt_p(x['all'][3])} | {fmt_d(x['1'])} | {fmt_p(x['1'][3])} | {fmt_d(x['2'])} | {fmt_p(x['2'][3])} |")
    md.append("")
    md.append("d 对上的按 d 向量（v2 风格提取）放进 v1 风格提示，和混合 d 向量比（Holm p）：\n")
    hdr("| 规模 / 运行 | 按 d 向量 | 混合 d 向量 | 准确率差 | Holm p | logit 差 | Holm p |")
    for n, r, v in have:
        t1, T = E(n, r, v)["T1"], E(n, r, v)["tests"]
        md.append(f"| {lab(n, r, v)} | {100 * t1['matched_d']:.0f}% | {100 * t1['acc']['fv:progression']:.0f}% | {fmt_d(T['T1 matched_d-own all acc'])} | "
                  f"{fmt_p(T['T1 matched_d-own all acc'][4])} | {fmt_d(T['T1 matched_d-own all lgt'], False)} | {fmt_p(T['T1 matched_d-own all lgt'][4])} |")
    md.append("")
    md.append("同一比较按 |d| 拆开（准确率差，精确符号检验，未校正）：\n")
    hdr("| 规模 / 运行 | 按 d − 混合：d=±1 | p | d=±2 | p |")
    for n, r, v in have:
        I = E(n, r, v)["info"]
        md.append(f"| {lab(n, r, v)} | {fmt_d(I['T1 matched-own |d|=1 acc'])} | {fmt_p(I['T1 matched-own |d|=1 acc'][3])} | "
                  f"{fmt_d(I['T1 matched-own |d|=2 acc'])} | {fmt_p(I['T1 matched-own |d|=2 acc'][3])} |")
    md.append("")
    # ---- per d
    md.append("## 表 2：四个 d 分开（v1 风格提示，α=1，p 未校正）\n")
    hdr("| 规模 / 运行 | d | n | 不注入 | 混合（新） | 混合（原） | 按 d（d 对上） | 随机头 | 新 − 不注入 | p | 新 − 随机头 | p | 新 − 其他最高 | p | margin：新 − 不注入 | p | 按 d − 不注入 | p | margin：按 d − 不注入 | p |")
    for n, r, v in have:
        for d in DS:
            x = E(n, r, v)["per_d"][d]
            md.append(f"| {lab(n, r, v)} | {d:+d} | {x['n']} | {100 * x['none']:.0f}% | {100 * x['own']:.0f}% | {100 * x['orig']:.0f}% | {100 * x['matched']:.0f}% | "
                      f"{100 * x['random']:.0f}% | {fmt_d(x['own_none'])} | {fmt_p(x['own_none'][3])} | {fmt_d(x['own_random'])} | {fmt_p(x['own_random'][3])} | "
                      f"{fmt_d(x['own_best'])} | {fmt_p(x['own_best'][3])} | {fmt_d(x['m_own_none'], False)} | {fmt_p(x['m_own_none'][3])} | "
                      f"{fmt_d(x['matched_none'])} | {fmt_p(x['matched_none'][3])} | {fmt_d(x['m_matched_none'], False)} | {fmt_p(x['m_matched_none'][3])} |")
    md.append("")
    # ---- step 1
    md.append("## 表 3：向量把答案推向哪里（和不注入比，p 未校正）\n")
    md.append("题目那一行是 [q0, q1]，q1 = q0 + d，答案 q1 + d。“顺着走 1 步”= q1 + sign(d)：|d|=1 时就是答案，|d|=2 时是错答；“反着走 1 步”= q1 − sign(d)。"
              "log P 差单位 nats（Wilcoxon），top-1 比例差单位百分点（精确符号检验）。margin = 正确答案的 logit 差。随机头是 3 组随机头的平均。\n")
    hdr("| 规模 / 运行 | 提示 | 向量 | 题 | n | log P(顺着走 1 步) | p | log P(反着走 1 步) | p | top-1 = 顺着走 1 步：不注入 → 注入 | 差 | p | top-1 ∈ q1±1：差 | p | 正确答案 margin | p |")
    cn = {"fv:progression": "混合（新）", "fv:progression_orig": "混合（原）", "prog:pooled": "合并", "matched": "按 d", "random": "随机头"}
    for n, r, v in have:
        for key, x in E(n, r, v)["step"].items():
            task, alpha, c, grp = key.split("#")
            if grp not in ("|d|=1", "|d|=2") or (task == "v2" and float(alpha) == 3.0 and grp == "|d|=1"):
                continue
            md.append(f"| {lab(n, r, v)} | {task} α={float(alpha):g} | {cn[c]} | {grp.replace('|d|=', 'd=±')} | {x['n']} | {fmt_d(x['lp_on'], False)} | {fmt_p(x['lp_on'][3])} | "
                      f"{fmt_d(x['lp_back'], False)} | {fmt_p(x['lp_back'][3])} | {100 * x['top_on_none']:.0f}% → {100 * x['top_on_vec']:.0f}% | {fmt_d(x['top_on'])} | "
                      f"{fmt_p(x['top_on'][3])} | {fmt_d(x['top_pm1'])} | {fmt_p(x['top_pm1'][3])} | {fmt_d(x['margin'], False)} | {fmt_p(x['margin'][3])} |")
    md.append("")
    md.append("按 d 的符号分开（v1 风格，α=1，混合 d 向量（新））：\n")
    hdr("| 规模 / 运行 | d | n | log P(顺着走 1 步) | p | log P(反着走 1 步) | p | top-1 = 顺着走 1 步：差 | p | 正确答案 margin | p |")
    for n, r, v in have:
        for d in DS:
            x = E(n, r, v)["step"].get(f"v1#1.0#fv:progression#d={d:+d}")
            if x:
                md.append(f"| {lab(n, r, v)} | {d:+d} | {x['n']} | {fmt_d(x['lp_on'], False)} | {fmt_p(x['lp_on'][3])} | {fmt_d(x['lp_back'], False)} | "
                          f"{fmt_p(x['lp_back'][3])} | {fmt_d(x['top_on'])} | {fmt_p(x['top_on'][3])} | {fmt_d(x['margin'], False)} | {fmt_p(x['margin'][3])} |")
    md.append("")
    md.append("按 d 的向量带不带符号、带不带步长（p 未校正）：d=±1 的题上比较符号对的按 d 向量和同 |d|、反符号的；d=±2 的题上比较 d 对上的 ±2 向量和同符号的 ±1 向量。\n")
    hdr("| 规模 / 运行 | 提示 | d=±1：n | 符号对 / 反符号 / 不注入 | 符号对 − 反符号 | p | margin 差 | p | 反符号 − 不注入 | p | d=±2：n | ±2 / 同符号 ±1 / 不注入 | ±2 − ±1 | p | margin 差 | p | ±1 − 不注入 | p |")
    for n, r, v in have:
        for k, x in E(n, r, v)["sign"].items():
            task, alpha = k.split("#")
            md.append(f"| {lab(n, r, v)} | {task} α={float(alpha):g} | {x['n1']} | {100 * x['right']:.0f}% / {100 * x['opp']:.0f}% / {100 * x['none1']:.0f}% | "
                      f"{fmt_d(x['right_opp'])} | {fmt_p(x['right_opp'][3])} | {fmt_d(x['m_right_opp'], False)} | {fmt_p(x['m_right_opp'][3])} | "
                      f"{fmt_d(x['opp_none'])} | {fmt_p(x['opp_none'][3])} | {x['n2']} | {100 * x['two']:.0f}% / {100 * x['one_same']:.0f}% / {100 * x['none2']:.0f}% | "
                      f"{fmt_d(x['two_one'])} | {fmt_p(x['two_one'][3])} | {fmt_d(x['m_two_one'], False)} | {fmt_p(x['m_two_one'][3])} | "
                      f"{fmt_d(x['one_none2'])} | {fmt_p(x['one_none2'][3])} |")
    md.append("")
    md.append("顺着走一步和反着走一步谁涨得多（v1 风格，α=1）：逐题算“顺着那个数的 log P 变化 − 反着那个数的 log P 变化”（向量对不注入），Wilcoxon，未校正。正数 = 顺着那边涨得多。\n")
    hdr("| 规模 / 运行 | 向量 | d=±1：顺着 / 反着 | 差 | p | d=−1：差 | p | d=+1：差 | p | d=±2：顺着 / 反着 | 差 | p | d=−2：差 | p | d=+2：差 | p |")
    for n, r, v in have:
        for c, cn_ in (("fv:progression", "混合（新）"), ("fv:progression_orig", "混合（原）")):
            D_ = E(n, r, v)["dir"]
            a, b, m2, p2 = D_[f"{c}#|d|=1"], D_[f"{c}#|d|=2"], D_[f"{c}#d=-2"], D_[f"{c}#d=+2"]
            m1, p1 = D_[f"{c}#d=-1"], D_[f"{c}#d=+1"]
            md.append(f"| {lab(n, r, v)} | {cn_} | {a['on']:+.2f} / {a['back']:+.2f} | {fmt_d(a['on_minus_back'], False)} | {fmt_p(a['on_minus_back'][3])} | "
                      f"{fmt_d(m1['on_minus_back'], False)} | {fmt_p(m1['on_minus_back'][3])} | {fmt_d(p1['on_minus_back'], False)} | {fmt_p(p1['on_minus_back'][3])} | "
                      f"{b['on']:+.2f} / {b['back']:+.2f} | {fmt_d(b['on_minus_back'], False)} | {fmt_p(b['on_minus_back'][3])} | "
                      f"{fmt_d(m2['on_minus_back'], False)} | {fmt_p(m2['on_minus_back'][3])} | {fmt_d(p2['on_minus_back'], False)} | {fmt_p(p2['on_minus_back'][3])} |")
    md.append("")
    md.append("正确答案的 margin（向量 − 不注入，v1 风格，α=1）：平均差，Wilcoxon p，和精确符号检验（变大 : 变小 的题数），未校正。\n")
    hdr("| 规模 / 运行 | 向量 | d=±1：平均 | Wilcoxon p | 变大:变小 | 符号检验 p | d=±2：平均 | Wilcoxon p | 变大:变小 | 符号检验 p |")
    for n, r, v in have:
        for c, cn_ in (("fv:progression", "混合（新）"), ("fv:progression_orig", "混合（原）")):
            S_ = E(n, r, v)["msign"]
            a, b = S_[f"{c}#|d|=1"], S_[f"{c}#|d|=2"]
            md.append(f"| {lab(n, r, v)} | {cn_} | {a['mean']:+.2f} | {fmt_p(a['p_wilcoxon'])} | {a['pos']}:{a['neg']} | {fmt_p(a['p_sign'])} | "
                      f"{b['mean']:+.2f} | {fmt_p(b['p_wilcoxon'])} | {b['pos']}:{b['neg']} | {fmt_p(b['p_sign'])} |")
    md.append("")
    md.append("随机头（3 组的平均）对“顺着 / 反着走一步”两个数的 log P 的最大改变（绝对值，nats），按提示和分组：\n")
    hdr("| 规模 / 运行 | v1 α=1：d=±1、d=±2 两组 | v1 α=1：逐 d | v2 α=1：d=±1、d=±2 两组 | v2 α=1：逐 d | v2 α=3：d=±2 | v2 α=3：逐 d |")
    for n, r, v in have:
        st_ = E(n, r, v)["step"]
        def mx(task, alpha, groups):
            vals = [abs(st_[k][q][0]) for k in [f"{task}#{alpha}#random#{g}" for g in groups] if k in st_ for q in ("lp_on", "lp_back")]
            return f"{max(vals):.2f}" if vals else "—"
        dg = [f"d={d:+d}" for d in DS]
        md.append(f"| {lab(n, r, v)} | {mx('v1', 1.0, ['|d|=1', '|d|=2'])} | {mx('v1', 1.0, dg)} | {mx('v2', 1.0, ['|d|=1', '|d|=2'])} | "
                  f"{mx('v2', 1.0, dg)} | {mx('v2', 3.0, ['|d|=2'])} | {mx('v2', 3.0, dg)} |")
    md.append("")
    # ---- interaction
    md.append("## 表 4：d=±1 和 d=±2 的效应差（混合 d 向量（新），v1 风格，α=1）\n")
    md.append("效应 = 逐题的“向量 − 不注入”或“向量 − 随机头”；差 = d=±1 的平均效应 − d=±2 的平均效应。区间在两组内各自 bootstrap，p 是 |d| 标签的置换检验（10000 次，不配对），未校正。\n")
    hdr("| 规模 / 运行 | 准确率：对不注入 | p | 准确率：对随机头 | p | margin：对不注入 | p | margin：对随机头 | p |")
    for n, r, v in have:
        x = E(n, r, v)["inter"]
        md.append(f"| {lab(n, r, v)} | {fmt_d(x['acc own-none'])} | {fmt_p(x['acc own-none'][3])} | {fmt_d(x['acc own-random'])} | {fmt_p(x['acc own-random'][3])} | "
                  f"{fmt_d(x['margin own-none'], False)} | {fmt_p(x['margin own-none'][3])} | {fmt_d(x['margin own-random'], False)} | {fmt_p(x['margin own-random'][3])} |")
    md.append("")
    # ---- original vector
    md.append("## 表 5：原来的混合 d 向量（`fv:progression_orig`）和重提的向量\n")
    md.append("原 v1 的 progression 提取数据按 `rule_fv.py` 的种子回放（不需要模型）。“不是题目”= 测试矩阵没在原 v1 的 train / valid 里当过题目；"
              "“不在提示里”= 也没在原 v1 的 train / valid 提示里当过示例。原向量在“全部”题上的成绩可能受这种重叠影响。原、新两个向量的提取还差在示例里 |d|=2 的占比"
              "（原约 52%，`pool` 约 22%，`uniform_d` 约 50%）和注入层（见做法表）。p 未校正。\n")
    hdr("| 规模 / 运行 | 子集 | d | n | 不注入 | 原 | 新 | 准确率：原 − 新 | p | 原 − 不注入 | p | 原 − 其他最高 | p | margin：原 − 新 | p | 原 − 不注入 | p | 新 − 不注入 | p |")
    for n, r, v in have:
        for key, x in E(n, r, v)["orig"].items():
            sub, grp = key.split("#")
            subn = {"all": "全部", "not a query": "不是题目", "not in prompts": "不在提示里"}[sub]
            if "none" not in x:
                md.append(f"| {lab(n, r, v)} | {subn} | {grp.replace('|d|=', '±')} | {x['n']} |" + " — |" * 15)
                continue
            md.append(f"| {lab(n, r, v)} | {subn} | {grp.replace('|d|=', '±')} | {x['n']} | {100 * x['none']:.0f}% | {100 * x['orig']:.0f}% | {100 * x['new']:.0f}% | "
                      f"{fmt_d(x['acc_orig_new'])} | {fmt_p(x['acc_orig_new'][3])} | {fmt_d(x['acc_orig_none'])} | {fmt_p(x['acc_orig_none'][3])} | "
                      f"{fmt_d(x['acc_orig_best'])} | {fmt_p(x['acc_orig_best'][3])} | {fmt_d(x['m_orig_new'], False)} | {fmt_p(x['m_orig_new'][3])} | "
                      f"{fmt_d(x['m_orig_none'], False)} | {fmt_p(x['m_orig_none'][3])} | {fmt_d(x['m_new_none'], False)} | {fmt_p(x['m_new_none'][3])} |")
    md.append("")
    md.append("v1 风格测试题（完整上下文答对的）里，在原 v1 提取数据里出现过的：\n")
    hdr("| 规模 / 运行 | d | n | 当过题目 | 当过题目或示例 |")
    for n, r, v in have_std:
        for g, x in E(n, r, v)["n_orig_flags"].items():
            md.append(f"| {lab(n, r, v)} | {g.replace('|d|=', '±')} | {x['n']} | {x['query']} | {x['prompt']} |")
    md.append("")
    # ---- v2-style
    md.append("## 表 6：按 d 的向量 vs 合并 / 混合 d 的向量（v2 风格提示：示例和题目同一个 d，α=3）\n")
    hdr("| 规模 / 运行 | n（d=−2/−1/+1/+2） | 不注入 | 按 d（自己） | 合并 prog:pooled | 混合 fv:progression | 随机头 | 按 d − 合并：全部 | Holm p | logit 差 | Holm p | d=±1 | Holm p | d=±2 | Holm p | 按 d − 混合 | Holm p | 混合 − 随机头 | Holm p |")
    for n, r, v in have:
        s, T = E(n, r, v)["T2"]["3.0"], E(n, r, v)["tests"]
        nb = "/".join(str(s["n_by_d"][d]) for d in DS)
        md.append(f"| {lab(n, r, v)} | {s['n']}（{nb}） | {100 * s['none']:.0f}% | {100 * s['own']:.0f}% | {100 * s['pooled']:.0f}% | {100 * s['mixed']:.0f}% | {100 * s['random']:.0f}% | "
                  f"{fmt_d(T['T2 own-pooled all acc'])} | {fmt_p(T['T2 own-pooled all acc'][4])} | {fmt_d(T['T2 own-pooled all lgt'], False)} | {fmt_p(T['T2 own-pooled all lgt'][4])} | "
                  f"{fmt_d(T['T2 own-pooled |d|=1 acc'])} | {fmt_p(T['T2 own-pooled |d|=1 acc'][4])} | {fmt_d(T['T2 own-pooled |d|=2 acc'])} | {fmt_p(T['T2 own-pooled |d|=2 acc'][4])} | "
                  f"{fmt_d(T['T2 own-mixed all acc'])} | {fmt_p(T['T2 own-mixed all acc'][4])} | {fmt_d(T['T2 mixed-random all acc'])} | {fmt_p(T['T2 mixed-random all acc'][4])} |")
    md.append("")
    md.append("按有没有提示行拆开（标准测试提示，α=3，p 未校正；“无提示行示例”那一套题全部没有这一行，见上表）：\n")
    hdr("| 规模 / 运行 | 提示行 | n（其中 d=±2） | 不注入 | 按 d | 合并 | 混合 | 按 d − 合并：全部 | p | d=±2 | p | 按 d − 混合 | p | 混合 − 不注入 | p |")
    for n, r, v in have_std:
        cc = E(n, r, v)["T2"]["3.0"]["cue"]
        for lab_c in ("with", "without"):
            if lab_c not in cc:
                continue
            x = cc[lab_c]
            md.append(f"| {lab(n, r, v)} | {'有' if lab_c == 'with' else '没有'} | {x['n']}（{x['n2']}） | {100 * x['none']:.0f}% | {100 * x['own']:.0f}% | {100 * x['pooled']:.0f}% | "
                      f"{100 * x['mixed']:.0f}% | {fmt_d(x['own_pooled'])} | {fmt_p(x['own_pooled'][3])} | {fmt_d(x['own_pooled_2'])} | {fmt_p(x['own_pooled_2'][3])} | "
                      f"{fmt_d(x['own_mixed'])} | {fmt_p(x['own_mixed'][3])} | {fmt_d(x['mixed_none'])} | {fmt_p(x['mixed_none'][3])} |")
    md.append("")
    md.append("不注入时，有提示行的题和没有的准确率差（v2 风格，置换检验）：\n")
    hdr("| 规模 / 运行 | 有提示行 − 没有 | p |")
    for n, r, v in have_std:
        x = E(n, r, v)["T2"]["3.0"]["cue"].get("none_diff")
        if x:
            md.append(f"| {lab(n, r, v)} | {fmt_d(x)} | {fmt_p(x[3])} |")
    md.append("")
    md.append("α=1 时（p 未校正），含混合 d 向量在 v2 风格题上按 |d| 的作用：\n")
    hdr("| 规模 / 运行 | 按 d | 合并 | 混合 | 按 d − 合并 | p | 按 d − 混合 | p | 混合 − 不注入：d=±1 | p | d=±2 | p | 混合 − 不注入 margin：d=±1 | p | d=±2 | p |")
    for n, r, v in have:
        s, I = E(n, r, v)["T2"]["1.0"], E(n, r, v)["info"]
        a_, m_ = s["mixed_none_by_absd"], s["m_mixed_none_by_absd"]
        md.append(f"| {lab(n, r, v)} | {100 * s['own']:.0f}% | {100 * s['pooled']:.0f}% | {100 * s['mixed']:.0f}% | {fmt_d(I['T2 alpha1 own-pooled all acc'])} | "
                  f"{fmt_p(I['T2 alpha1 own-pooled all acc'][3])} | {fmt_d(I['T2 alpha1 own-mixed all acc'])} | {fmt_p(I['T2 alpha1 own-mixed all acc'][3])} | "
                  f"{fmt_d(a_['1'])} | {fmt_p(a_['1'][3])} | {fmt_d(a_['2'])} | {fmt_p(a_['2'][3])} | {fmt_d(m_['1'], False)} | {fmt_p(m_['1'][3])} | "
                  f"{fmt_d(m_['2'], False)} | {fmt_p(m_['2'][3])} |")
    md.append("")
    md.append("按 d − 混合（v2 风格），按 |d| 拆开（准确率差，精确符号检验，未校正）：\n")
    hdr("| 规模 / 运行 | α=3：d=±1 | p | α=3：d=±2 | p | α=1：d=±1 | p | α=1：d=±2 | p |")
    for n, r, v in have:
        a3, a1_ = E(n, r, v)["T2"]["3.0"]["own_mixed_by_absd"], E(n, r, v)["T2"]["1.0"]["own_mixed_by_absd"]
        md.append(f"| {lab(n, r, v)} | {fmt_d(a3['1'])} | {fmt_p(a3['1'][3])} | {fmt_d(a3['2'])} | {fmt_p(a3['2'][3])} | "
                  f"{fmt_d(a1_['1'])} | {fmt_p(a1_['1'][3])} | {fmt_d(a1_['2'])} | {fmt_p(a1_['2'][3])} |")
    md.append("")
    # ---- runs side by side
    md.append("## 表 7：各运行并排（v1 风格，α=1；混合 d 向量（新））\n")
    hdr("| 规模 | 运行 | 自己 − 其他最高：全部 | d=±1 | d=±2 | d=±2：自己 − 不注入 | d=±2：margin 对不注入 | d=±2：log P(顺着走 1 步) | d=±2：log P(反着走 1 步) | 按 d − 混合（全部） | v2 α=3：按 d − 合并 |")
    for n, r, v in have:
        T, I, st = E(n, r, v)["tests"], E(n, r, v)["info"], E(n, r, v)["step"]
        x2 = st["v1#1.0#fv:progression#|d|=2"]
        md.append(f"| {n} | {RUN_NOTE.get(r, r)}{VAR_NOTE[v]} | {fmt_d(T['T1 own-best all acc'])} | {fmt_d(T['T1 own-best |d|=1 acc'])} | {fmt_d(T['T1 own-best |d|=2 acc'])} | "
                  f"{fmt_d(I['T1 own-none |d|=2 acc'])} | {fmt_d(x2['margin'], False)} | {fmt_d(x2['lp_on'], False)} | {fmt_d(x2['lp_back'], False)} | "
                  f"{fmt_d(T['T1 matched_d-own all acc'])} | {fmt_d(T['T2 own-pooled all acc'])} |")
    md.append("")
    # ---- the 11/08-09 held-out re-test
    md.append("## 表 8：11/08–09 留出重测里 7B 那条 d=±2 结果，在新题上分两件事看\n")
    md.append("11/08–09 留出重测（`stats_tables.md` F4）用的是原来的混合 d 向量，那批题 87–88% 是 d=±1，d=±2 只有 22–26 道。"
              "这里分开看：（一）同一个原向量在这次的 d=±2 测试题上；（二）这次重新提取的向量。新测试题里大部分 d=±2 矩阵当过原向量的提取题目，"
              "没当过的那些就是 F4 用过的矩阵，所以（一）算不上独立重复。标准测试提示，p 未校正。\n")
    hdr("| 规模 | F4：n | F4：原 − 不注入 | p | F4：margin | p | 新题 d=±2：n（当过原提取题目 / 其余，其中是 F4 矩阵的） | 原 − 不注入 | p | margin | p | 其余那些：原 − 不注入 | margin | 重提（pool）− 不注入 | margin | 重提（uniform_d）− 不注入 | margin |")
    for n in SIZES:
        if n not in F4 or "prog_resplit" not in R.get(n, {}):
            continue
        e0 = R[n]["prog_resplit"]["std"]
        a2 = e0["orig"]["all#|d|=2"]
        nq = e0["orig"].get("not a query#|d|=2", {})
        nfl = e0["n_orig_flags"]["|d|=2"]
        rest = [m for m in e0["d2_matrices_fc"] if m not in ORIG_Q]
        in_f4 = sum(m in F4[n]["matrices"] for m in rest)
        ud = R[n].get("prog_resplit_ud", {}).get("std")
        udc = (fmt_d(ud["orig"]["all#|d|=2"]["acc_new_none"]), fmt_d(ud["orig"]["all#|d|=2"]["m_new_none"], False)) if ud else ("—", "—")
        f = F4[n]
        md.append(f"| {n} | {f['n']} | {fmt_d(f['acc'])} | {fmt_p(f['acc'][3])} | {fmt_d(f['m'], False)} | {fmt_p(f['m'][3])} | "
                  f"{a2['n']}（{nfl['query']} / {a2['n'] - nfl['query']}，{in_f4} 个） | {fmt_d(a2['acc_orig_none'])} | {fmt_p(a2['acc_orig_none'][3])} | "
                  f"{fmt_d(a2['m_orig_none'], False)} | {fmt_p(a2['m_orig_none'][3])} | "
                  f"{fmt_d(nq.get('acc_orig_none')) if 'acc_orig_none' in nq else '—'} | {fmt_d(nq.get('m_orig_none'), False) if 'm_orig_none' in nq else '—'} | "
                  f"{fmt_d(a2['acc_new_none'])} | {fmt_d(a2['m_new_none'], False)} | {udc[0]} | {udc[1]} |")
    md.append("")
    md.append("n、“当过原提取题目 / 其余”和各差值只用这次完整上下文答对的题；“其中是 F4 矩阵的”对照的是 F4 的全部 d=±2 测试矩阵（不论那次答没答对）。\n")
    # ---- Holm family
    md.append("## 表 9：Holm 族的 17 个检验（每个模型、运行、测试提示各一族）\n")
    hdr("| 规模 / 运行 | 检验 | 估计 [95% 区间] | 原始 p | Holm p |")
    tn = {"T1 own-best all acc": "表 1：自己 − 其他最高，全部，准确率", "T1 own-best all lgt": "表 1：自己 − 其他最高，全部，logit 差",
          "T1 own-best |d|=1 acc": "表 1：自己 − 其他最高，d=±1，准确率", "T1 own-best |d|=1 lgt": "表 1：自己 − 其他最高，d=±1，logit 差",
          "T1 own-best |d|=2 acc": "表 1：自己 − 其他最高，d=±2，准确率", "T1 own-best |d|=2 lgt": "表 1：自己 − 其他最高，d=±2，logit 差",
          "T1 own-random all acc": "表 1：自己 − 随机头，准确率", "T1 own-random all lgt": "表 1：自己 − 随机头，logit 差",
          "T1 matched_d-own all acc": "表 1 下：按 d − 混合，准确率", "T1 matched_d-own all lgt": "表 1 下：按 d − 混合，logit 差",
          "T2 own-pooled all acc": "表 6：按 d − 合并，全部，准确率", "T2 own-pooled all lgt": "表 6：按 d − 合并，全部，logit 差",
          "T2 own-pooled |d|=1 acc": "表 6：按 d − 合并，d=±1，准确率", "T2 own-pooled |d|=2 acc": "表 6：按 d − 合并，d=±2，准确率",
          "T2 own-mixed all acc": "表 6：按 d − 混合，准确率", "T2 own-mixed all lgt": "表 6：按 d − 混合，logit 差",
          "T2 mixed-random all acc": "表 6：混合 − 随机头，准确率"}
    for n, r, v in have:
        for k, x in E(n, r, v)["tests"].items():
            md.append(f"| {lab(n, r, v)} | {tn[k]} | {fmt_d(x, k.endswith('acc'))} | {fmt_p(x[3])} | {fmt_p(x[4])} |")
    md.append("")
    # ---- cue split, v1 style; swap twins
    md.append("## 表 10：v1 风格题按有没有提示行拆开；前两行对调的重复矩阵（混合 d 向量（新），α=1，p 未校正）\n")
    hdr("| 规模 / 运行 | 提示行 | n（其中 d=±2） | 不注入 | 自己 | 自己 − 其他最高 | p | d=±2 | p | 自己 − 不注入 | p |")
    for n, r, v in have_std:
        for lab_c in ("with", "without"):
            x = E(n, r, v)["cue1"].get(lab_c)
            if x:
                md.append(f"| {lab(n, r, v)} | {'有' if lab_c == 'with' else '没有'} | {x['n']}（{x['n2']}） | {100 * x['none']:.0f}% | {100 * x['own']:.0f}% | "
                          f"{fmt_d(x['own_best'])} | {fmt_p(x['own_best'][3])} | {fmt_d(x['own_best_2'])} | {fmt_p(x['own_best_2'][3])} | "
                          f"{fmt_d(x['own_none'])} | {fmt_p(x['own_none'][3])} |")
    md.append("")
    md.append("测试矩阵按行会和 train / valid 重复：有的测试矩阵把前两行对调就是某个 train / valid 矩阵（“对调双胞胎”）。这些题不注入、注入混合向量的准确率，以及“新 − 不注入”效应的组间差（置换检验）：\n")
    hdr("| 规模 / 运行 | 对调双胞胎 / 其他 | 不注入 | 混合（新） | 不注入：差 | p | 新 − 不注入：差 | p |")
    for n, r, v in have_std:
        x = E(n, r, v)["swap"]
        if x["none_diff"]:
            md.append(f"| {lab(n, r, v)} | {x['n_twin']} / {x['n_other']} | {100 * x['none'][0]:.0f}% / {100 * x['none'][1]:.0f}% | {100 * x['own'][0]:.0f}% / {100 * x['own'][1]:.0f}% | "
                      f"{fmt_d(x['none_diff'])} | {fmt_p(x['none_diff'][3])} | {fmt_d(x['own_none_diff'])} | {fmt_p(x['own_none_diff'][3])} |")
    md.append("")
    # ---- table 11: repeated shots per test set; test matrices shared between runs
    md.append("## 表 11：两套测试集的示例；各运行共享的测试矩阵\n")
    md.append("“两个示例相同”= 一道题的 2 个示例是同一个 train 矩阵（v1、v2 风格的测试题合在一起数，不论完整上下文答没答对）。无提示行测试集的示例从更少的矩阵里抽，d=±2 的题尤其如此。\n")
    hdr("| 规模 / 运行 | 标准：d=±1 | 标准：d=±2 | 无提示行：d=±1 | 无提示行：d=±2 |")
    for n, r, v in have_std:
        du = E(n, r, v)["meta"].get("dup_shots") or {}
        cell = lambda k: f"{du[k][0]}/{du[k][1]}（{100 * du[k][0] / du[k][1]:.0f}%）" if k in du else "—"
        md.append(f"| {lab(n, r, v)} | {cell('std#|d|=1')} | {cell('std#|d|=2')} | {cell('nc#|d|=1')} | {cell('nc#|d|=2')} |")
    md.append("")
    md.append("各运行和 `pool` 运行共享的 v1 风格测试矩阵（d=±2 每个 d 的 39 个矩阵全用，所以只数 d=±1；每个 d 抽 50 个）：\n")
    hdr("| 规模 / 运行 | d=−1 | d=+1 |")
    for n, r, v in have_std:
        if r == "prog_resplit":
            continue
        tp, tr = (os.path.join(root, f"Qwen2.5-{n}", x, "test_shots.json") for x in ("prog_resplit", r))
        if not (os.path.exists(tp) and os.path.exists(tr)):
            continue
        A, Bv = json.load(open(tp))["v1_test"], json.load(open(tr))["v1_test"]
        dd_ = lambda m: int(m[1]) - int(m[0])
        sh_ = {d: len({x[0] for x in A if x and dd_(x[0]) == d} & {x[0] for x in Bv if x and dd_(x[0]) == d}) for d in (-1, 1)}
        md.append(f"| {lab(n, r, v)} | {sh_[-1]} | {sh_[1]} |")
    md.append("")
open(os.path.join(out, "prog_resplit.md"), "w").write("\n".join(md))


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, set):
        return sorted(o)
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


json.dump(jsonable(R), open(os.path.join(out, "prog_resplit.json"), "w"), indent=1)

# ---------- LaTeX table for the report's appendix (settled part: per-d vs pooled, v2-style, alpha 3, pool runs) ----------
def tex_cell(t, n):
    if t is None or np.isnan(t[0]):
        return "--"
    p = t[3]
    ps = "$p<0.001$" if p < 1e-3 else f"$p={p:.3f}$"
    return (f"\\shortstack{{${100 * t[0]:+.0f}$ $[{100 * t[1]:+.0f}, {100 * t[2]:+.0f}]$\\\\ "
            f"\\scriptsize {ps}, $n={n}$}}")


def robust_text():
    """one sentence on the uniform_d reruns and the cue-free test prompts, from the same numbers as prog_resplit.md"""
    worst = []
    for n in SIZES:
        for r in RUNS:
            for v in ("std", "nc"):
                if (r, v) == ("prog_resplit", "std") or v not in R.get(n, {}).get(r, {}):
                    continue
                T = R[n][r][v]["tests"]
                a, b = T["T2 own-pooled all acc"], T["T2 own-pooled |d|=2 acc"]
                if a[4] >= 0.05 or b[4] >= 0.05:
                    worst.append((n, r, v, a, b))
    s_ = (r"The reruns with \texttt{--v1\_shots uniform\_d} (all four models; 7B with three seeds) and the test prompts whose "
          r"examples contain no cue row point the same way")
    if not worst:
        return s_ + "."
    parts = []
    for n, r, v, a, b in worst:
        runname = "uniform\\_d" if "ud" in r else "pool"
        prompts = " with cue-free prompts" if v == "nc" else ""
        pm2 = "$d=\\pm2$"
        parts.append(f"Qwen2.5-{n} {runname}{prompts}: all $d$ ${100 * a[0]:+.0f}$ (Holm $p={a[4]:.3f}$), "
                     f"{pm2} ${100 * b[0]:+.0f}$ (Holm $p={b[4]:.3f}$)")
    ex = "; ".join(parts)
    return s_ + r", except " + ex + "."


robust_sentence = robust_text()
rows_tex = []
for n in SIZES:
    e0 = R.get(n, {}).get("prog_resplit", {}).get("std")
    if not e0:
        continue
    s, T = e0["T2"]["3.0"], e0["tests"]
    cc = s["cue"]
    cells = [tex_cell(T["T2 own-pooled all acc"], s["n"]), tex_cell(T["T2 own-pooled |d|=2 acc"], s["by_absd"]["2"]["n"])]
    for lab_c in ("with", "without"):
        x = cc.get(lab_c)
        cells += [tex_cell(x["own_pooled"], x["n"]), tex_cell(x["own_pooled_2"], x["n2"])] if x else ["--", "--"]
    rows_tex.append(f"Qwen2.5-{n} & " + " & ".join(cells) + r" \\")
tex = [r"% generated by stats_prog_resplit.py; numbers as in stats/prog_resplit.md (table 6 and its cue-row split); needs booktabs, graphicx",
       r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
       r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lcccccc}", r"\toprule",
       r" & \multicolumn{2}{c}{All test prompts} & \multicolumn{2}{c}{With a cue row} & \multicolumn{2}{c}{Without a cue row} \\",
       r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
       r"Model & all $d$ & $d=\pm2$ & all $d$ & $d=\pm2$ & all $d$ & $d=\pm2$ \\", r"\midrule"] + rows_tex + [
       r"\bottomrule", r"\end{tabular}}",
       r"\caption{Per-$d$ progression vectors versus the pooled progression vector on the re-split held-out items "
       r"(first runs with \texttt{--v1\_shots pool}, standard test prompts; examples share the query's $d$, shuffled third "
       r"cells, injection strength $\alpha=3$). Each cell: accuracy of the "
       r"per-$d$ vector minus accuracy of the pooled vector, in percentage points, with a 95\% bootstrap interval over items "
       r"(2{,}000 resamples), the two-sided exact sign test on the paired items (uncorrected), and the number of items $n$ "
       r"(items the model solves with the full context). A cue row is an example row whose first two cells equal the query "
       r"row's; shuffling the third cells leaves a wrong answer in it. Test matrices never occur in any prompt used to extract "
       r"the vectors or to choose heads and layers. The two tests on all prompts remain at $p<0.001$ after the Holm "
       r"correction over the 17 tests of each model. " + robust_sentence + r"}",
       r"\label{tab:resplit}", r"\end{table}"]
open(os.path.join(out, "prog_resplit_table.tex"), "w").write("\n".join(tex) + "\n")
print(f"wrote {os.path.join(out, 'prog_resplit.md')}, prog_resplit.json, prog_resplit_table.tex for {[lab(n, r, v) for n, r, v in have]}")
