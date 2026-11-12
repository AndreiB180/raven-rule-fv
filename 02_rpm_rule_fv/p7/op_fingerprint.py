"""Operation fingerprints of the v1 rule vectors on held-out items (p7 / op_fingerprint, 11/09).

usage: python -I p7/op_fingerprint.py [results dir] [out dir]
       defaults: <02_rpm_rule_fv>/results and <02_rpm_rule_fv>/stats/p7 (writes op_fingerprint.md / op_fingerprint.json)
       Reads only stored files (no model, no GPU); about 1 minute, most of it loading the four items.csv.gz.

Question: injected into OTHER rules' items, what answer does each v1 rule vector push?

Data: results/srvA_1108/Qwen2.5-<size>/stats_eval/items.csv.gz (stats_eval.py: held-out v1 items, corrupted context,
alpha 1, log P of the ten digit tokens per item and condition). As in stats_analysis.py section F, only items the model
answers correctly in full context are used; the top-1 token is the digit argmax(lp0..lp9) when top_is_digit, otherwise
it is not a digit ("correct" = top-1 is the answer, the same definition as stats_analysis.py; checked against
stats/stats.json below).

Categories of the top-1 answer, from the matrix string "r0|r1|r2" (context rows r0, r1; q0, q1 = first two cells of r2;
the third cell of r2 is the answer):
  copy-last    q1
  copy-first   q0
  step         q1 + (q1 - q0), defined when q1 != q0 and the value is in 1..9 (a zero step would be copy-last)
  ctx-succ     second cell of a context row whose first cell is q1, defined when such a row exists (on every 3x3 Latin
               square it exists and is the dist3 answer)
  in-ctx       any other digit of r0 / r1 that is neither q0 nor q1
  other digit; non-digit (the top-1 token is not a digit)
Shares are exclusive: the first category in this order that matches. Hit rates of one category are non-exclusive (top-1
equals the category's value) and are taken over the items where the category is defined. Category margin = max log P
over the category's digits - max log P over the other digits (nats), > 0 exactly when the best digit is in the category
(stats_analysis.py's margin when the category is the answer).
The corrupted prompt keeps the first two cells of every context row and shuffles the third cells over the 8 context rows
of the prompt (K = 2 shots + the query matrix), so ctx-succ and the in-ctx digits of cells 1-2 ("visible context digits",
c12) are shown unchanged in the query block; third cells may be shown in another row.

Tests (paired over items; bootstrap 2000 resamples for intervals; exact sign test for 0/1 or mean-of-0/1 outcomes,
Wilcoxon signed-rank for margins; same functions as stats_analysis.py):
  family A (asked for): fv:constant, fv:copy -> copy-last; fv:progression -> step; fv:distribute_three -> ctx-succ, on
           every other rule's items where that category is defined: hit rate of the vector vs none and vs random heads
           (mean of random0-2); Holm within model over all family-A tests.
  family B: the same comparisons on the category margin (Wilcoxon); Holm within model over family B.
  family S (what v_dist3 does instead; Holm within model over family S): S1 v_dist3 -> a visible context digit (c12) on
           each other rule's items; S2 copy items with a lookup and another visible context digit: preference for the
           lookup digit over the other visible digits (per digit), v_dist3 vs none; S3 progression items split by where
           the answer is shown (as the lookup / in cells 1-2 but not as the lookup / not in cells 1-2): accuracy.
  family H (32B only; Holm over family H): constant vectors rebuilt from 80 AtP heads and 10 / 80 exact-CIE heads
           (stats_eval_headsel) -> copy-last on the other rules' items, against that run's own none / random conditions.
  Descriptive only (no tests): fv:arithmetic -> q0 + q1; v_dist3's position preference among visible context digits;
           where the remaining answers were shown in the rebuilt prompts.
Random heads exist only for the four rule targets (stats_eval.py builds them from the target rule's head means and injects
them at the target rule's layer); copy items have no random-head control.

Prompt rebuild: stats_eval.py draws every held-out item, shot and label shuffle from random.Random(1000) (train / valid
splits from rule_fv.py's and prog_succ.py's seeds), so the corrupted prompts are rebuilt here with rpm_gen, no model. The
rebuilt query matrices must equal the stored ones item by item, and the first v2 item (drawn right after the last v1
prompt) must match too, else the script stops.
"""
import json
import os
import random
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True                          # importing rpm_gen must not write into the project
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
import rpm_gen as G  # noqa: E402

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "results")
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(BASE, "stats", "p7")
os.makedirs(out, exist_ok=True)
SRVA = os.path.join(root, "srvA_1108")
SIZES = ["3B", "7B", "14B", "32B"]
RULES = ["constant", "progression", "distribute_three", "arithmetic", "copy"]
SH = {"constant": "const", "progression": "prog", "distribute_three": "dist3", "arithmetic": "arith", "copy": "copy"}
CATS = ["copy_last", "copy_first", "step", "ctx_succ", "in_ctx", "other_digit", "non_digit"]
LAB = {"copy_last": "copy-last", "copy_first": "copy-first", "step": "step", "ctx_succ": "ctx-succ", "in_ctx": "in-ctx",
       "other_digit": "other digit", "non_digit": "non-digit", "answer": "correct", "sum": "q0+q1", "c12": "visible ctx digit"}
OWN = {"constant": "copy_last", "copy": "copy_last", "progression": "step", "distribute_three": "ctx_succ"}
LPS = [f"lp{d}" for d in range(10)]
Z = 1.959963984540054
B = 2000
rng = np.random.default_rng(0)                          # bootstrap of paired differences
rng_s = np.random.default_rng(1)                        # bootstrap of descriptive means of the three random-head draws


# ---------- statistics (same definitions as stats_analysis.py) ----------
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


def boot_mean(x, g=None):
    g = rng if g is None else g
    x = np.asarray(x, float)
    bs = x[g.integers(0, len(x), (B, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def pair_acc(a, b):
    """Paired difference a - b of 0/1 (or mean-of-0/1) outcomes: bootstrap CI, exact sign test (= exact McNemar for 0/1)."""
    dlt = np.asarray(a, float) - np.asarray(b, float)
    m, lo, hi = boot_mean(dlt)
    pos, neg = int((dlt > 0).sum()), int((dlt < 0).sum())
    p = stats.binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0
    return {"diff": m, "lo": lo, "hi": hi, "p": float(p), "n_pos": pos, "n_neg": neg, "n": len(dlt)}


def pair_margin(a, b):
    """Paired difference a - b of margins: mean, bootstrap CI, Wilcoxon signed-rank p."""
    dlt = np.asarray(a, float) - np.asarray(b, float)
    m, lo, hi = boot_mean(dlt)
    p = stats.wilcoxon(dlt).pvalue if np.any(dlt != 0) else 1.0
    return {"diff": m, "lo": lo, "hi": hi, "p": float(p), "n": len(dlt)}


def rate(x):
    """Mean of per-item outcomes: Wilson interval for 0/1 outcomes, bootstrap for means of the three random-head draws."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"k": 0, "n": 0, "rate": np.nan, "lo": np.nan, "hi": np.nan}
    if np.all((x == 0) | (x == 1)):
        p, lo, hi = wilson(int(x.sum()), len(x))
        return {"k": int(x.sum()), "n": len(x), "rate": p, "lo": lo, "hi": hi}
    m, lo, hi = boot_mean(x, rng_s)
    return {"k": float(x.sum()), "n": len(x), "rate": m, "lo": lo, "hi": hi}


def holm_into(entries, keys, tag):
    """Holm over every entries[i][k] present (k in keys); writes p_holm and the family size."""
    fam = [(e, k) for e in entries for k in keys if k in e]
    for (e, k), q in zip(fam, holm([e[k]["p"] for e, k in fam])):
        e[k]["p_holm"], e[k]["family"], e[k]["family_size"] = float(q), tag, len(fam)
    return len(fam)


pct = lambda x: "n/a" if x is None or np.isnan(x) else f"{100 * x:.0f}%"
fmt_p = lambda p: "< 0.001" if p < 1e-3 else f"{p:.3f}"
fmt_r = lambda e: "n/a" if not e["n"] else f"{pct(e['rate'])} [{pct(e['lo'])}, {pct(e['hi'])}]"
fmt_d = lambda e: f"{100 * e['diff']:+.0f} [{100 * e['lo']:+.0f}, {100 * e['hi']:+.0f}]"
fmt_m = lambda e: f"{e['diff']:+.2f} [{e['lo']:+.2f}, {e['hi']:+.2f}]"


# ---------- items and categories ----------
def parse(m):
    r = [[int(c) for c in row] for row in m.split("|")]
    assert len(r) == 3 and all(len(x) == 3 for x in r), m
    ctx, (q0, q1, ans) = r[:2], r[2]
    st = 2 * q1 - q0
    return {"q0": q0, "q1": q1, "ans": ans, "ctx": ctx, "step": st if q1 != q0 and 1 <= st <= 9 else None,
            "succ": sorted({row[1] for row in ctx if row[0] == q1}), "n_succ_rows": sum(row[0] == q1 for row in ctx),
            "in_ctx": sorted({v for row in ctx for v in row} - {q0, q1}), "sum": q0 + q1 if q0 + q1 <= 9 else None,
            "c12": sorted({v for row in ctx for v in row[:2]} - {q0, q1})}


POS = ["r0", "r1", "r0c1", "r0c2", "r1c1", "r1c2"]


def masks(P):
    n = len(P)
    M = {c: np.zeros((n, 10), bool) for c in ("copy_last", "copy_first", "step", "ctx_succ", "in_ctx", "answer", "sum", "c12")}
    M.update({f"pos_{k}": np.zeros((n, 10), bool) for k in POS})
    for i, p in enumerate(P):
        M["copy_last"][i, p["q1"]] = M["copy_first"][i, p["q0"]] = M["answer"][i, p["ans"]] = True
        if p["step"] is not None:
            M["step"][i, p["step"]] = True
        if p["sum"] is not None:
            M["sum"][i, p["sum"]] = True
        M["ctx_succ"][i, p["succ"]] = True
        M["in_ctx"][i, p["in_ctx"]] = True
        M["c12"][i, p["c12"]] = True
        # where a visible context digit sits: row j (only in that row's cells 1-2) and cell (j, k) (only there)
        cells = {(j, k): p["ctx"][j][k] for j in (0, 1) for k in (0, 1)}
        for v in p["c12"]:
            at = [jk for jk, x in cells.items() if x == v]
            if len({j for j, _ in at}) == 1:
                M[f"pos_r{at[0][0]}"][i, v] = True
            if len(at) == 1:
                M[f"pos_r{at[0][0]}c{at[0][1] + 1}"][i, v] = True
    return M


def classes(top, M):
    """Exclusive class index (position in CATS) of each item's top-1 answer: first matching category wins."""
    i, t, isd = np.arange(len(top)), np.clip(top, 0, 9), top >= 0
    cls = np.where(isd, 5, 6)
    for j in range(4, -1, -1):                           # assign in reverse order so that the first match wins
        cls[isd & M[CATS[j]][i, t]] = j
    return cls


EXCL = CATS[:4] + ["in_ctx_c12", "in_ctx_third", "other_digit", "non_digit"]


def excl(o, M):
    """Per item, exclusive class indicators (mean over the three draws for random heads); in-ctx is split into a visible
    context digit (cells 1-2 of r0 / r1) and a digit that is only a third cell of r0 / r1."""
    res = {c: [] for c in EXCL}
    for t in o["tops"]:
        cls = classes(t, M)
        vis = (t >= 0) & M["c12"][np.arange(len(t)), np.clip(t, 0, 9)]
        for j, c in enumerate(CATS[:4]):
            res[c].append(cls == j)
        res["in_ctx_c12"].append((cls == 4) & vis)
        res["in_ctx_third"].append((cls == 4) & ~vis)
        res["other_digit"].append(cls == 5)
        res["non_digit"].append(cls == 6)
    return {c: np.mean(v, 0) for c, v in res.items()}


def outcome(lp, top, M):
    """Per item: non-exclusive hits and margins of the categories, and the top-1 digit (-1 = not a digit)."""
    i, t, isd = np.arange(len(top)), np.clip(top, 0, 9), top >= 0
    hit = {c: isd & M[c][i, t] for c in M}
    marg = {}
    for c in ("copy_last", "step", "ctx_succ", "answer", "sum", "c12"):
        m = M[c]
        a, b = np.where(m, lp, -np.inf).max(1), np.where(~m, lp, -np.inf).max(1)
        marg[c] = np.where(m.any(1), a - b, np.nan)
    return {"hit": {c: v.astype(float) for c, v in hit.items()}, "marg": marg, "tops": [top]}


def mean_outcome(outs):
    return {"hit": {c: np.mean([o["hit"][c] for o in outs], 0) for c in outs[0]["hit"]},
            "marg": {c: np.mean([o["marg"][c] for o in outs], 0) for c in outs[0]["marg"]},
            "tops": [o["tops"][0] for o in outs]}


def hit_of(o, mask):
    """Per item: top-1 digit in an arbitrary per-item digit mask (mean over the three draws for random heads)."""
    i = np.arange(mask.shape[0])
    return np.mean([(t >= 0) & mask[i, np.clip(t, 0, 9)] for t in o["tops"]], 0)


def load_target(df, target):
    """Items of one target solved in full context: parsed matrices, masks, outcomes per condition (alpha 1)."""
    d = df[(df.target == target) & (df.alpha == 1.0) & df.full_correct.astype(bool)]
    if not len(d):
        return None
    items = np.sort(d.item.unique())
    mat = d[d.cond == "none"].set_index("item").matrix.reindex(items)
    P = [parse(m) for m in mat]
    M = masks(P)
    O = {}
    for cond, g in d.groupby("cond"):
        g = g.set_index("item").reindex(items)
        assert not g[LPS].isna().any().any() and (g.matrix == mat).all(), (target, cond)
        lp = g[LPS].to_numpy(float)
        top = np.where(g.top_is_digit.astype(bool).to_numpy(), lp.argmax(1), -1)
        O[cond] = outcome(lp, top, M)
    rnd = sorted(c for c in O if c.startswith("random"))
    return {"items": items, "mat": mat, "P": P, "M": M, "O": O, "rand": mean_outcome([O[c] for c in rnd]) if rnd else None}


def load_model(name, sub="stats_eval"):
    f = os.path.join(SRVA, f"Qwen2.5-{name}", sub, "items.csv.gz")
    if not os.path.exists(f):
        return None, None
    df = pd.read_csv(f, dtype={"matrix": str})
    df = df[df.task == "v1"]
    return df, {r: x for r in RULES if (x := load_target(df, r)) is not None}


def cond_of(T, cond):
    return T["rand"] if cond == "random" else T["O"][cond]


def defined(T, c):
    return T["M"][c].any(1)


J = {"meta": {"script": "p7/op_fingerprint.py", "data": "results/srvA_1108/Qwen2.5-<size>/stats_eval/items.csv.gz (task v1, alpha 1)",
              "items": "held-out v1 items solved in full context (full_correct), as stats_analysis.py section F",
              "categories": LAB, "precedence": CATS, "bootstrap": B, "own_category": OWN,
              "random_heads": "mean of random0-2 (target rule's head means at 10 random heads, injected at the target rule's layer); "
                              "not run on copy items"}}
DATA, VEC, RAW = {}, {}, {}
for name in SIZES:
    df, T = load_model(name)
    if T is None:
        continue
    DATA[name], RAW[name] = T, df
    VEC[name] = [r for r in RULES if f"fv:{r}" in T["constant"]["O"]]
MODELS = list(DATA)
J["vectors"] = VEC
J["n_items"] = {name: {r: len(T["items"]) for r, T in DATA[name].items()} for name in MODELS}

# ---------- self-check against stats_analysis.py section F (stats/stats.json) ----------
sj = os.path.join(BASE, "stats", "stats.json")
chk = {}
if os.path.exists(sj):
    F = json.load(open(sj))["heldout"]
    for name in MODELS:
        for r, e in F[name]["v1"].items():
            T = DATA[name][r]
            mine = {"n": len(T["items"]), "none": T["O"]["none"]["hit"]["answer"].mean(),
                    "own": T["O"][f"fv:{r}"]["hit"]["answer"].mean(), "random": T["rand"]["hit"]["answer"].mean()}
            ok = mine["n"] == e["n"] and abs(mine["none"] - e["none"][0]) < 1e-12 and abs(mine["own"] - e["own"][0]) < 1e-12 \
                and abs(mine["random"] - e["random"]) < 1e-12
            assert ok, (name, r, mine, e)
            chk[f"{name}/{r}"] = True
J["self_check_vs_stats_json"] = chk

# ---------- structure: where each category is defined; dist3 answer = lookup ----------
STRUCT = {}
for name in MODELS:
    allv1 = RAW[name][RAW[name].cond == "none"]
    STRUCT[name] = {}
    for r in RULES:
        g = allv1[allv1.target == r]
        if not len(g):
            continue
        P = [parse(m) for m in g.matrix]
        fc = g.full_correct.astype(bool).to_numpy()
        row = {}
        for lab, sel in (("all", np.ones(len(P), bool)), ("solved", fc)):
            Q = [p for p, s in zip(P, sel) if s]
            row[lab] = {"n": len(Q), "succ_defined": sum(bool(p["succ"]) for p in Q),
                        "succ_two_rows": sum(p["n_succ_rows"] > 1 for p in Q),
                        "succ_eq_answer": sum(p["ans"] in p["succ"] for p in Q),
                        "answer_eq_lookup_unique": sum(p["succ"] == [p["ans"]] for p in Q),
                        "step_defined": sum(p["step"] is not None for p in Q),
                        "step_eq_answer": sum(p["step"] == p["ans"] for p in Q),
                        "answer_in_c12": sum(p["ans"] in p["c12"] for p in Q),
                        "mean_c12": float(np.mean([len(p["c12"]) for p in Q])) if Q else np.nan,
                        "mean_in_ctx": float(np.mean([len(p["in_ctx"]) for p in Q])) if Q else np.nan}
        if r == "distribute_three":                    # every query matrix is a 3x3 Latin square; answer = rpm_gen's rule
            sq = [[p["ctx"][0], p["ctx"][1], [p["q0"], p["q1"], p["ans"]]] for p in P]
            row["latin_squares"] = int(sum(all(len(set(x)) == 3 for x in m) and all(len({x[j] for x in m}) == 3 for j in range(3))
                                           for m in sq))
            row["rpm_gen_predict_eq_answer"] = int(sum(G.predict("distribute_three", [p["q0"], p["q1"]], p["ctx"]) == p["ans"] for p in P))
        STRUCT[name][r] = row
J["structure"] = STRUCT
for name in MODELS:                                     # the coincidence the task expects (and the Latin-square argument)
    d3 = STRUCT[name]["distribute_three"]
    assert d3["all"]["answer_eq_lookup_unique"] == d3["all"]["n"] == d3["latin_squares"] == d3["rpm_gen_predict_eq_answer"]

# ---------- shares per model x target x condition ----------
HITC = ("answer", "copy_last", "copy_first", "step", "ctx_succ", "in_ctx", "sum", "c12")
SHARES = {}
for name in MODELS:
    SHARES[name] = {}
    for r, T in DATA[name].items():
        conds = ["none"] + (["random"] if T["rand"] is not None else []) + [f"fv:{x}" for x in VEC[name]]
        SHARES[name][r] = {}
        for cond in conds:
            o = cond_of(T, cond)
            x = excl(o, T["M"])
            x["in_ctx"] = x["in_ctx_c12"] + x["in_ctx_third"]
            assert np.allclose(sum(x[c] for c in CATS), 1)
            e = {"n": len(T["items"]), "shares": {c: rate(v) for c, v in x.items()}, "hit": {}}
            for c in HITC:
                dfn = defined(T, c)
                e["hit"][c] = rate(o["hit"][c][dfn]) | {"n_def": int(dfn.sum())}
            SHARES[name][r][cond] = e
J["shares"] = SHARES

# ---------- family A (sign tests) and B (Wilcoxon on margins): own category on the other rules' items ----------
REASON = {("constant", "ctx_succ"): "no context row starts with q1 on constant items (the three rows hold three different values)",
          ("constant", "step"): "q1 = q0 on constant items, so there is no step (a zero step is copy-last)"}
TESTS = {}
for name in MODELS:
    A = []
    for x in ("constant", "copy", "progression", "distribute_three"):
        if x not in VEC[name]:
            continue
        c = OWN[x]
        for r, T in DATA[name].items():
            if r == x:
                continue
            dfn = defined(T, c)
            e = {"vector": x, "target": r, "cat": c, "n": len(dfn), "n_def": int(dfn.sum())}
            if not dfn.any():
                e["not_testable"] = REASON.get((r, c), "category undefined on every item")
                A.append(e)
                continue
            ox, on = T["O"][f"fv:{x}"], T["O"]["none"]
            e["eq_answer"] = int((T["M"][c] & T["M"]["answer"]).any(1)[dfn].sum())
            e["x"], e["none"] = rate(ox["hit"][c][dfn]), rate(on["hit"][c][dfn])
            e["acc_vs_none"] = pair_acc(ox["hit"][c][dfn], on["hit"][c][dfn])
            e["mrg_vs_none"] = pair_margin(ox["marg"][c][dfn], on["marg"][c][dfn])
            if T["rand"] is not None:
                orr = T["rand"]
                e["random"] = rate(orr["hit"][c][dfn])
                e["acc_vs_rand"] = pair_acc(ox["hit"][c][dfn], orr["hit"][c][dfn])
                e["mrg_vs_rand"] = pair_margin(ox["marg"][c][dfn], orr["marg"][c][dfn])
            else:
                e["no_random"] = "stats_eval.py ran no random-head control on copy items"
            A.append(e)
    holm_into(A, ("acc_vs_none", "acc_vs_rand"), "A")
    holm_into(A, ("mrg_vs_none", "mrg_vs_rand"), "B")
    TESTS[name] = A
J["family_A_B"] = TESTS

# ---------- family S: what v_dist3 pushes on the other rules' items ----------
SFAM, SPROG = {}, {}
for name in MODELS:
    S = []
    for r, T in DATA[name].items():                    # S1: a visible context digit (cells 1-2 of r0 / r1, not q0 / q1)
        if r == "distribute_three":
            continue
        M, ox, on, orr = T["M"], T["O"]["fv:distribute_three"], T["O"]["none"], T["rand"]
        dfn = M["c12"].any(1)
        hx, hn = hit_of(ox, M["c12"])[dfn], hit_of(on, M["c12"])[dfn]
        e = {"test": "S1", "target": r, "n": int(dfn.sum()), "n_items": len(dfn), "mean_digits": float(M["c12"][dfn].sum(1).mean()),
             "x": rate(hx), "none": rate(hn), "vs_none": pair_acc(hx, hn)}
        if orr is not None:
            hr = hit_of(orr, M["c12"])[dfn]
            e["random"], e["vs_rand"] = rate(hr), pair_acc(hx, hr)
        S.append(e)
    T = DATA[name]["copy"]                             # S2: lookup digit vs the other visible context digits (copy items)
    M = T["M"]
    L = M["ctx_succ"] & M["c12"]
    Oth = M["c12"] & ~L
    el = L.any(1) & Oth.any(1)
    k = Oth.sum(1)[el]
    pref = lambda o: hit_of(o, L)[el] - hit_of(o, Oth)[el] / k
    e = {"test": "S2", "target": "copy", "n": int(el.sum()), "mean_other_digits": float(k.mean())}
    for lab, cond in (("x", "fv:distribute_three"), ("none", "none")):
        o = T["O"][cond]
        e[f"{lab}_lookup"], e[f"{lab}_other_any"] = rate(hit_of(o, L)[el]), rate(hit_of(o, Oth)[el])
        e[f"{lab}_other_per_digit"] = float((hit_of(o, Oth)[el] / k).mean())
    e["vs_none"] = pair_acc(pref(T["O"]["fv:distribute_three"]), pref(T["O"]["none"]))
    S.append(e)
    T = DATA[name]["progression"]                      # S3: progression items by where the answer is shown
    M, A_ = T["M"], T["M"]["answer"]
    via = (M["ctx_succ"] & A_).any(1)
    vis = (M["c12"] & A_).any(1) & ~via
    nov = ~(M["c12"] & A_).any(1)
    assert not (via & nov).any() and (via | vis | nov).all()
    SPROG[name] = {}
    for lab, sel in (("answer_is_lookup", via), ("answer_in_c12_not_lookup", vis), ("answer_not_in_c12", nov)):
        hx, hn, hr = (hit_of(cond_of(T, c), A_)[sel] for c in ("fv:distribute_three", "none", "random"))
        e = {"test": "S3", "target": "progression", "subset": lab, "n": int(sel.sum()), "x": rate(hx), "none": rate(hn),
             "random": rate(hr), "vs_none": pair_acc(hx, hn), "vs_rand": pair_acc(hx, hr)}
        S.append(e)
        SPROG[name][lab] = {c: rate(hit_of(cond_of(T, c), A_)[sel]) for c in ["none", "random"] + [f"fv:{v}" for v in VEC[name]]}
    holm_into(S, ("vs_none", "vs_rand"), "S")
    SFAM[name] = S
J["family_S_dist3"] = SFAM
J["progression_by_answer_position"] = SPROG

# ---------- descriptive: which visible context digit v_dist3 picks (position in the query block) ----------
POSD = {}
for name in MODELS:
    POSD[name] = {}
    for r, T in DATA[name].items():
        if r == "distribute_three":
            continue
        POSD[name][r] = {}
        for cond in ["fv:distribute_three", "none"] + (["random"] if T["rand"] is not None else []):
            o = cond_of(T, cond)
            POSD[name][r][cond] = {k: rate(hit_of(o, T["M"][f"pos_{k}"])[T["M"][f"pos_{k}"].any(1)]) for k in POS}
J["dist3_position_preference"] = POSD


# ---------- prompt rebuild (stats_eval.py's generation, no model): where were the remaining answers shown? ----------
K_SHOTS = 2
KEY = lambda m: tuple(map(tuple, m))


def rebuild_used_v1(seed=0, n=(("train", 200), ("valid", 120), ("test", 200))):
    """Train / valid query matrices of rule_fv.py (stats_eval.py rebuild_v1: same calls, same draws)."""
    rg = random.Random(seed)
    ALL = G.RULES + ["copy"]
    new_item = lambda r: G.gen_copy_item(rg) if r == "copy" else G.gen_item(r, rg)
    shot = lambda r: G.gen_copy_item(rg)["matrix"] if r == "copy" else G.gen_matrix(r, rg)
    pool = {r: [shot(r) for _ in range(300)] for r in ALL}
    used = {}
    for r in ALL:
        q = set()
        for split, m in n:
            for _ in range(m):
                it = new_item(r)
                shots = rg.sample(pool[r], K_SHOTS)
                for v in ("full", "corrupted", "zero"):
                    G.build_prompt(it, shots, v, rg)
                if split != "test":
                    q.add(KEY(it["matrix"]))
        used[r] = q
    return used


def prog_matrix(d, rg):
    while True:
        m = G.gen_matrix("progression", rg)
        if m[0][1] - m[0][0] == d:
            return m


def rebuild_used_v2_first(seed=1, d=-2, n=(("train", 120), ("valid", 80), ("test", 120))):
    """Train / valid query matrices of prog_succ.py for d = -2 (the first d stats_eval.py rebuilds; same draws)."""
    rg = random.Random(seed)
    q = set()
    for split, m in n:
        for _ in range(m):
            while (it := G.make_item("progression", prog_matrix(d, rg))) is None:
                pass
            shots = [prog_matrix(d, rg) for _ in range(K_SHOTS)]
            for v in ("full", "corrupted", "zero"):
                G.build_prompt(dict(it, d=d), shots, v, rg)
            if split != "test":
                q.add(KEY(it["matrix"]))
    return q


def rebuild_heldout(rules_x, used1, used2, seed=1000, n_rule=200):
    """stats_eval.py's v1 loop: held-out items, shots, corrupted prompts; then the first v2 prog:-2 item."""
    rg = random.Random(seed)
    res = {}
    for r in rules_x + ["copy"]:
        new_item = (lambda: G.gen_copy_item(rg)) if r == "copy" else (lambda r=r: G.gen_item(r, rg))
        shot_m = (lambda: G.gen_copy_item(rg)["matrix"]) if r == "copy" else (lambda r=r: G.gen_matrix(r, rg))
        test, seen = [], set()
        for _ in range(20000):
            if len(test) >= n_rule:
                break
            it = new_item()
            k_ = KEY(it["matrix"])
            if k_ in used1[r] or k_ in seen:
                continue
            seen.add(k_)
            test.append(it)
        for n, it in enumerate(test):
            shots = []
            while len(shots) < K_SHOTS:
                m = shot_m()
                if KEY(m) != KEY(it["matrix"]):
                    shots.append(m)
            G.build_prompt(it, shots, "full", rg)
            cor = G.build_prompt(it, shots, "corrupted", rg)
            if cor is not None:
                res[(r, n)] = (it["matrix"], cor)
    while True:
        it = G.make_item("progression", prog_matrix(-2, rg))
        if it is not None and KEY(it["matrix"]) not in used2:
            return res, it["matrix"]


def prompt_rows(cor):
    """Corrupted prompt -> (shot rows, query-block context rows, query row) as shown."""
    blocks = [[[int(x) for x in re.findall(r"\[(\d)\]", line)] for line in b.split("\n")] for b in cor.split("\n\n")]
    shots, last = [row for b in blocks[:-1] for row in b], blocks[-1]
    assert all(len(x) == 3 for x in shots + last[:-1]) and len(last[-1]) == 2 and len(last) == 3
    return shots, last[:-1], last[-1]


fmt_m3 = lambda m: "|".join("".join(map(str, r)) for r in m)
used1_, used2_ = rebuild_used_v1(), rebuild_used_v2_first()
VIS, REB = {}, {}
for name in MODELS:
    rules_x = [r for r in G.RULES if r in VEC[name]]
    reb, v2first = rebuild_heldout(rules_x, used1_, used2_)
    raw = RAW[name][RAW[name].cond == "none"].set_index(["target", "item"]).matrix
    v2 = pd.read_csv(os.path.join(SRVA, f"Qwen2.5-{name}", "stats_eval", "items.csv.gz"), dtype={"matrix": str})
    v2 = v2[(v2.task == "v2") & (v2.target == "prog:-2") & (v2.cond == "none")].sort_values("item").matrix.iloc[0]
    same = set(reb) == set(raw.index) and all(fmt_m3(reb[k][0]) == raw[k] for k in raw.index)
    assert same and fmt_m3(v2first) == v2, f"{name}: rebuilt prompts differ from items.csv.gz"
    REB[name] = {"n_prompts": len(reb), "matrices_equal": True, "first_v2_item_equal": True}
    VIS[name] = {}
    for r, T in DATA[name].items():
        n = len(T["items"])
        blk_lab, shot_dig = np.zeros((n, 10), bool), np.zeros((n, 10), bool)
        for i, (it, p) in enumerate(zip(T["items"], T["P"])):
            m, cor = reb[(r, int(it))]
            shots, block, query = prompt_rows(cor)
            assert query == [p["q0"], p["q1"]] and [x[:2] for x in block] == [x[:2] for x in p["ctx"]]
            blk_lab[i, [x[2] for x in block]] = True
            shot_dig[i, [v for x in shots for v in x]] = True
        shown = blk_lab | shot_dig
        rest = ~(T["M"]["copy_last"] | T["M"]["copy_first"] | T["M"]["c12"])     # answers that are not q0, q1 or a visible ctx digit
        cats = {"block_label": rest & blk_lab, "shots_only": rest & ~blk_lab & shot_dig, "not_shown": rest & ~shown}
        VIS[name][r] = {cond: {c: rate(hit_of(cond_of(T, cond), m_)) for c, m_ in cats.items()}
                        for cond in ["none"] + (["random"] if T["rand"] is not None else []) + [f"fv:{x}" for x in VEC[name]]}
        VIS[name][r]["_third_cells_in_block"] = float(np.mean([len({x[2] for x in prompt_rows(reb[(r, int(it))][1])[1]} &
                                                                    {x[2] for x in p["ctx"]}) > 0 for it, p in zip(T["items"], T["P"])]))
J["prompt_rebuild"] = REB
J["visibility_of_other_answers"] = VIS

# ---------- family H (32B): constant vectors rebuilt from more / better heads -> copy-last ----------
HFAM, HOWN = [], {}
dfh, TH = load_model("32B", "stats_eval_headsel")
HV = ["fvk:constant:atp10", "fvk:constant:atp80", "fvk:constant:exact10", "fvk:constant:exact80"]
if TH is not None and "32B" in DATA:
    k_ = ["target", "item"]                            # same held-out items as the main 32B run (all stored v1 items)
    a_ = dfh[dfh.cond == "none"].set_index(k_).matrix.sort_index()
    b_ = RAW["32B"][RAW["32B"].cond == "none"].set_index(k_).matrix.sort_index()
    assert a_.index.equals(b_.index) and (a_ == b_).all()
    H_SOLVED = {r: (len(T["items"]), len(DATA["32B"][r]["items"]), len(np.intersect1d(T["items"], DATA["32B"][r]["items"])))
                for r, T in TH.items()}
    for v in HV:
        HOWN[v] = {"own_constant_acc": rate(TH["constant"]["O"][v]["hit"]["answer"]),
                   "diff_vs_none": pair_acc(TH["constant"]["O"][v]["hit"]["answer"], TH["constant"]["O"]["none"]["hit"]["answer"])}
        HOWN[v]["diff_vs_none"].pop("p")                # descriptive: interval only
        for r, T in TH.items():
            if r == "constant":
                continue
            ox, on = T["O"][v], T["O"]["none"]
            e = {"vector": v, "target": r, "n": len(T["items"]), "x": rate(ox["hit"]["copy_last"]), "none": rate(on["hit"]["copy_last"]),
                 "copy_first_x": rate(ox["hit"]["copy_first"]), "correct_x": rate(ox["hit"]["answer"]), "correct_none": rate(on["hit"]["answer"])}
            tested = v != "fvk:constant:atp10"          # atp10 is fv:constant itself (tested in family A): descriptive here
            if tested:
                e["vs_none"] = pair_acc(ox["hit"]["copy_last"], on["hit"]["copy_last"])
            if T["rand"] is not None:
                e["random"] = rate(T["rand"]["hit"]["copy_last"])
                if tested:
                    e["vs_rand"] = pair_acc(ox["hit"]["copy_last"], T["rand"]["hit"]["copy_last"])
            HFAM.append(e)
    holm_into(HFAM, ("vs_none", "vs_rand"), "H")
J["family_H_32B_constant_headsel"] = {"own_items": HOWN, "tests": HFAM,
                                      "solved_items_headsel_main_overlap": H_SOLVED if TH is not None else None}

# ---------- descriptive: fv:arithmetic -> q0 + q1 ----------
ARI = {}
for name in MODELS:
    if "arithmetic" not in VEC[name]:
        continue
    ARI[name] = {}
    for r, T in DATA[name].items():
        dfn = defined(T, "sum")
        hx, hn = T["O"]["fv:arithmetic"]["hit"]["sum"][dfn], T["O"]["none"]["hit"]["sum"][dfn]
        e = {"n_def": int(dfn.sum()), "x": rate(hx), "none": rate(hn), "diff_vs_none": pair_acc(hx, hn)}
        e["diff_vs_none"].pop("p")                      # descriptive: interval only
        ARI[name][r] = e
J["arithmetic_sum_descriptive"] = ARI



# =====================================================================================================================
# summary: every qualitative statement is asserted, so changed data stop the script instead of writing a wrong summary
# =====================================================================================================================
def span(xs, signed=False):
    xs = [100 * x for x in xs if x is not None and not np.isnan(x)]
    f = (lambda v: f"{v:+.0f}") if signed else (lambda v: f"{v:.0f}")
    lo, hi = f(min(xs)), f(max(xs))
    return lo if lo == hi else (f"{lo} 到 {hi}" if signed else f"{lo}–{hi}")


def acells(name, vecs, targets=None):
    return [e for e in TESTS[name] if e["vector"] in vecs and "not_testable" not in e and (targets is None or e["target"] in targets)]


small = [e for n in MODELS if n != "32B" for e in acells(n, ("constant", "copy"))]
assert all(e["acc_vs_none"]["p_holm"] < 0.05 and e["acc_vs_none"]["diff"] > 0 for e in small)
c32, p32 = acells("32B", ("constant",)), acells("32B", ("copy",))
own32 = SHARES["32B"]["constant"]["fv:constant"]["hit"]["answer"]["rate"]
h80 = [e for e in HFAM if e["vector"] == "fvk:constant:atp80"]
assert h80 and all(e["vs_none"]["p_holm"] < 0.01 for e in h80)
prog = [(n, e) for n in MODELS for e in acells(n, ("progression",))]
prog_sig = [(n, e) for n, e in prog if e["acc_vs_none"]["p_holm"] < 0.05 or e.get("acc_vs_rand", {"p_holm": 1.0})["p_holm"] < 0.05]
assert len(prog_sig) <= 1
d3p = [(n, e) for n in MODELS for e in acells(n, ("distribute_three",), ("progression",))]
d3o = [(n, e) for n in MODELS for e in acells(n, ("distribute_three",), ("copy", "arithmetic"))]
assert all(e["acc_vs_none"]["p_holm"] > 0.05 and e.get("acc_vs_rand", {"p_holm": 1.0})["p_holm"] > 0.05 for _, e in d3o)
assert all(e["acc_vs_none"]["diff"] > 0 for _, e in d3p)
d3p_sig = [n for n, e in d3p if e["acc_vs_none"]["p_holm"] < 0.05 or e["acc_vs_rand"]["p_holm"] < 0.05]
s1 = [e for n in MODELS for e in SFAM[n] if e["test"] == "S1"]
assert all(e["vs_none"]["p_holm"] < 0.01 and e["vs_none"]["diff"] > 0 for e in s1)
s2 = [e for n in MODELS for e in SFAM[n] if e["test"] == "S2"]
assert all(e["vs_none"]["p_holm"] > 0.05 for e in s2)
s3 = {lab: [(n, e) for n in MODELS for e in SFAM[n] if e.get("subset") == lab]
      for lab in ("answer_is_lookup", "answer_in_c12_not_lookup", "answer_not_in_c12")}
assert all(e["vs_none"]["diff"] > 0 for _, e in s3["answer_in_c12_not_lookup"] + s3["answer_is_lookup"])
assert all(e["vs_none"]["diff"] < 0 for _, e in s3["answer_not_in_c12"])
s3_small = [e for lab in s3 for n, e in s3[lab] if n != "32B"]
s3_32 = [e for lab in s3 for n, e in s3[lab] if n == "32B"]
assert all(e["vs_none"]["p_holm"] < 0.05 for e in s3_small)
s3_32_sig = any(e["vs_none"]["p_holm"] < 0.05 for e in s3_32)
coinc = {n: (STRUCT[n]["distribute_three"]["all"]["answer_eq_lookup_unique"], STRUCT[n]["distribute_three"]["all"]["n"]) for n in MODELS}
assert all(a == b for a, b in coinc.values())
assert all(STRUCT[n]["distribute_three"]["all"]["mean_c12"] == 1 and STRUCT[n]["distribute_three"]["all"]["answer_in_c12"] == coinc[n][1]
           for n in MODELS)
ari_o = [(n, r, e) for n in ARI for r, e in ARI[n].items() if r != "arithmetic"]
ari_x = [(n, e) for n in ARI for r, e in ARI[n].items() if r == "arithmetic"]
ari_nz = [(n, r) for n, r, e in ari_o if e["diff_vs_none"]["lo"] > 0 or e["diff_vs_none"]["hi"] < 0]

bsig = lambda vec: [(n, e) for n in MODELS for e in acells(n, (vec,))
                    if e["mrg_vs_none"]["p_holm"] < 0.05 or e.get("mrg_vs_rand", {"p_holm": 1.0})["p_holm"] < 0.05]
b_prog, b_d3 = bsig("progression"), bsig("distribute_three")
assert all(e["mrg_vs_none"]["diff"] > 0 for _, e in b_prog + b_d3)
bcells = lambda L: "、".join(f"{n} {SH[e['target']]}" for n, e in L)


def bvals(L):
    """Range of the margin differences vs none (nats) over family-B cells."""
    xs = [e["mrg_vs_none"]["diff"] for _, e in L]
    lo, hi = f"{min(xs):+.2f}", f"{max(xs):+.2f}"
    return lo if lo == hi else f"{lo} 到 {hi}"


c7 = [SHARES["7B"][r]["fv:constant"]["shares"] for r in SHARES["7B"] if r != "constant"] if "7B" in SHARES else []
assert all(x["copy_first"]["rate"] >= 0.75 * x["copy_last"]["rate"] for x in c7)
SUMMARY = [
    f"1. constant 和 copy 向量注入别的规则的题，推的是抄查询行里的数：3B–14B 的 {len(small)} 格里答 q1（copy-last）的是 "
    f"{span([e['x']['rate'] for e in small])}%，同一批题不注入时 {span([e['none']['rate'] for e in small])}%，Holm 后全部 p < 0.05"
    f"（{sum(e['acc_vs_none']['p_holm'] < 0.001 for e in small)} 格 p < 0.001）；7B 的 constant 向量答 q0（copy-first）的也有 "
    f"{span([x['copy_first']['rate'] for x in c7])}%，和答 q1 的相当。32B 的 fv:copy 答 q1 的是 {span([e['x']['rate'] for e in p32])}%"
    f"（不注入 {span([e['none']['rate'] for e in p32])}%）；32B 的 fv:constant（AtP 选的 10 个头）在自己的题上也只有 {pct(own32)}，"
    f"答 q1 的只到 {span([e['x']['rate'] for e in c32])}%，换成 80 个 AtP 头重建后是 {span([e['x']['rate'] for e in h80])}%"
    f"（不注入 {span([e['none']['rate'] for e in h80])}%，表 6a）。",
    f"2. progression 向量在别的规则的题上不推“按差继续”（step）：{len(prog)} 格和不注入的差是 {span([e['acc_vs_none']['diff'] for _, e in prog], True)} 个百分点，"
    + ("Holm 后没有一格显著。" if not prog_sig else
       f"Holm 后显著的只有 {prog_sig[0][0]} 的 {SH[prog_sig[0][1]['target']]} 题一格（{fmt_d(prog_sig[0][1]['acc_vs_none'])}，p = {fmt_p(prog_sig[0][1]['acc_vs_none']['p_holm'])}）。")
    + (f"按 margin（family B），{bcells(b_prog)} 这 {len(b_prog)} 格 step 数字的 margin 升了 {bvals(b_prog)} nats。" if b_prog else ""),
    f"3. dist3 向量推 ctx-succ（以 q1 开头那一行的第二格）的证据弱：progression 题上比不注入高 {span([e['acc_vs_none']['diff'] for _, e in d3p], True)} 个百分点，"
    f"但那里 ctx-succ 就是正确答案，Holm 后（对不注入或随机头）显著的只有 {'、'.join(d3p_sig) if d3p_sig else '没有'}；copy、arithmetic 题上都不显著；constant 题上没有以 q1 开头的行。"
    + (f"按 margin，显著的是 {bcells(b_d3)}（{bvals(b_d3)} nats）。" if b_d3 else ""),
    f"4. dist3 向量推的是“上下文行前两格里有、查询行里没有的数字”：别的规则的题上这类答案从不注入的 {span([e['none']['rate'] for e in s1])}% 升到 "
    f"{span([e['x']['rate'] for e in s1])}%（{len(s1)} 格 Holm 后都 p < 0.01）。copy 题上它不偏向查表的那个数字（和不注入比，偏好差 "
    f"{span([e['vs_none']['diff'] for e in s2], True)} 个百分点，每个规模 {min(e['n'] for e in s2)}–{max(e['n'] for e in s2)} 题，都不显著）。progression 题上，答案出现在前两格但不在查表位置时，它和不注入的准确率差是 "
    f"{span([e['vs_none']['diff'] for _, e in s3['answer_in_c12_not_lookup']], True)} 个百分点，答案不在前两格时是 "
    f"{span([e['vs_none']['diff'] for _, e in s3['answer_not_in_c12']], True)}；按答案位置分的三组在 3B–14B 上 Holm 后都 p ≤ {max(e['vs_none']['p_holm'] for e in s3_small):.3f}，"
    + ("32B 也显著。" if s3_32_sig else "32B 方向相同、不显著。"),
    f"5. dist3 题上查表答案就是正确答案：四个规模各 {coinc['3B'][1]} 道 dist3 留出题全部一致（3×3 拉丁方的性质），这时前两格里不在查询行的数字也只有这一个，"
    "所以 dist3 题本身分不开“查表”和“补上缺的那个数”，换到别的规则的题上才分得开。",
    f"6. arithmetic 向量（3B、14B、32B）几乎不改变答案：答 q0+q1 的比例和不注入差 {span([e['diff_vs_none']['diff'] for _, _, e in ari_o], True)} 个百分点"
    + (f"（区间不含 0 的只有 {'、'.join(f'{n} {SH[r]}' for n, r in ari_nz)}）" if ari_nz else "") +
    f"，在自己的题上准确率差 {span([e['diff_vs_none']['diff'] for _, e in ari_x], True)}，区间都含 0。",
]
assert all(e["diff_vs_none"]["lo"] <= 0 <= e["diff_vs_none"]["hi"] for _, e in ari_x)
CELLS4 = ("r0c1", "r0c2", "r1c1", "r1c2")
pos_r0c1 = [POSD[n][r]["fv:distribute_three"]["r0c1"]["rate"] for n in MODELS for r in ("copy", "progression")]
pos_other = [POSD[n][r]["fv:distribute_three"][k]["rate"] for n in MODELS for r in ("copy", "progression") for k in CELLS4[1:]]
pos_none = [POSD[n][r]["none"]["r0c1"]["rate"] for n in MODELS for r in ("copy", "progression")]
assert all(max(CELLS4, key=lambda k: POSD[n][r]["fv:distribute_three"][k]["rate"]) == "r0c1" for n in MODELS for r in ("copy", "progression"))

# =====================================================================================================================
# markdown
# =====================================================================================================================
VN = {"constant": "const", "progression": "prog", "distribute_three": "dist3", "arithmetic": "arith", "copy": "copy"}
CN = lambda c: {"none": "不注入", "random": "随机头"}.get(c, c.replace("fv:", "v_").replace("distribute_three", "dist3")
                                                          .replace("progression", "prog").replace("constant", "const").replace("arithmetic", "arith"))
P_ = lambda e, k: fmt_p(e[k]["p_holm"]) if k in e else "—"
D_ = lambda e, k, f=fmt_d: f(e[k]) if k in e else "—"
R_ = lambda e, k: pct(e[k]["rate"]) if k in e else "—"
hw = lambda lo_n, hi_n: max(max(s["rate"] - s["lo"], s["hi"] - s["rate"]) for n in MODELS for r in SHARES[n] for c, e in SHARES[n][r].items()
                            for s in e["shares"].values() if lo_n <= s["n"] <= hi_n and c != "random")

md = ["# 规则向量的“操作指纹”：注入别的规则的题，推出什么答案\n",
      "留出题（`stats_eval.py`，srvA），打乱上下文，α=1，只用完整上下文答对的题。脚本 `p7/op_fingerprint.py`，全部数值在 `op_fingerprint.json`。\n",
      "**结论**\n"] + SUMMARY + [""]
md.append("## 0. 口径\n")
skips = []                                             # rules that rule_fv.py did not extract (srvA re-run logs)
for n in MODELS:
    lg = os.path.join(SRVA, f"Qwen2.5-{n}", "v1_K2", "log.txt")
    if os.path.exists(lg):
        skips += [f"{n}：{m.group(1)}" for m in re.finditer(r"skip (\w+: valid full-context acc [\d.]+ < [\d.]+)", open(lg).read())]
J["not_extracted"] = skips
md.append(f"- 数据：`results/srvA_1108/Qwen2.5-<规模>/stats_eval/items.csv.gz` 的 v1 部分，α=1。题数 n 见各表（3B / 14B / 32B 是同一批题，7B 的 copy 题另是一批）。"
          f"7B 没有 arithmetic 的向量和题：`rule_fv.py` 没有提取（日志：{'；'.join(skips) if skips else '无记录'}），`stats_eval.py` 只测提取了的规则。"
          f"“正确” = top-1 是答案数字，和 `stats_analysis.py` F 节同一个定义；F1 的不注入、自己的向量、随机头三个准确率在 12 个（规模, 规则）上和 `stats/stats.json` 逐一相等。")
md.append("- 类别（看 top-1 数字；矩阵串 r0|r1|r2，查询行是 r2 的前两格 q0 q1）：copy-last = q1；copy-first = q0；step = q1 + (q1 − q0)，q1 ≠ q0 且落在 1..9 时才有；"
          "ctx-succ = 以 q1 开头的那条上下文行的第二格，有这样的行才有；in-ctx = r0、r1 里其他不等于 q0、q1 的数字；other digit；non-digit（top-1 不是数字）。"
          "份额按这个顺序互斥归类（先匹配的算），加起来 100%；单个类别的命中率不互斥，只在这个类别有定义的题上算。")
md.append("- 打乱上下文只把各行第三格在提示的 8 条上下文行之间洗牌（K=2 个示例矩阵 + 查询矩阵的 2 行），各行前两格原样保留，所以 ctx-succ 和“上下文行前两格里不在查询行的数字”"
          "（下文叫“可见上下文数字”）在查询块里原样可见；上下文行原来的第三格可能出现在别的行。")
md.append("- 随机头 = random0–2 的平均：目标规则的头均值放在 10 个随机头上，注入在目标规则的层（和被比较的向量的层不一定相同）。copy 题没有随机头：`stats_eval.py` 只给 rules_x（提取了向量的 RAVEN 规则：3B、14B、32B 四条，7B 三条）造随机头，copy 不在 rules_x 里，所以存下来的数据里没有这个对照，表里写“—”。")
fa = {n: TESTS[n][0]["acc_vs_none"]["family_size"] if "acc_vs_none" in TESTS[n][0] else max(e.get("acc_vs_none", {}).get("family_size", 0) for e in TESTS[n]) for n in MODELS}
fs = {n: max(e["vs_none"]["family_size"] for e in SFAM[n]) for n in MODELS}
md.append(f"- 检验：逐题配对。命中率 / 准确率差用精确符号检验（两边都是 0/1 时就是精确 McNemar），margin 差用 Wilcoxon 符号秩检验，区间都是对题 bootstrap 2000 次。"
          f"Holm 都在一个模型内部、一个族内部做：A = 表 1 的符号检验（{', '.join(f'{n} {fa[n]} 个' for n in MODELS)}）；B = 表 1 的 margin 检验（个数同 A）；"
          f"S = 第 4 节的检验（{', '.join(f'{n} {fs[n]} 个' for n in MODELS)}）；H = 表 6a（只有 32B，{len([e for e in HFAM if 'vs_none' in e]) + len([e for e in HFAM if 'vs_rand' in e])} 个）。"
          f"表里的 p 都是 Holm 校正后的；没给 p 的数只作描述。\n")

# ---- table 1
md.append("## 1. 向量推不推自己那条规则的答案（family A：符号检验；family B：margin）\n")
md.append("const、copy 向量看 copy-last，prog 向量看 step，dist3 向量看 ctx-succ。n = 这个类别有定义的题数 / 全部题数；“= 答案”是其中类别的值正好就是这道题正确答案的题数。"
          "“向量”一列是命中率和 Wilson 95% 区间；差是百分点，[ ] 是 bootstrap 95% 区间。margin = 类别数字的 log P 减去其余数字里最大的 log P（nats）。\n")
md.append("| 规模 | 向量 → 题 | 类别 | n | = 答案 | 向量 | 不注入 | 随机头 | 向量 − 不注入 | p | 向量 − 随机头 | p | margin 差 vs 不注入 | p | margin 差 vs 随机头 | p |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
untest = []
for n in MODELS:
    for e in TESTS[n]:
        if "not_testable" in e:
            untest.append(f"{n} {VN[e['vector']]} → {VN[e['target']]}（{LAB[e['cat']]}）")
            continue
        md.append(f"| {n} | {VN[e['vector']]} → {VN[e['target']]} | {LAB[e['cat']]} | {e['n_def']} / {e['n']} | {e['eq_answer']} | {fmt_r(e['x'])} | "
                  f"{pct(e['none']['rate'])} | {R_(e, 'random')} | {D_(e, 'acc_vs_none')} | {P_(e, 'acc_vs_none')} | {D_(e, 'acc_vs_rand')} | {P_(e, 'acc_vs_rand')} | "
                  f"{D_(e, 'mrg_vs_none', fmt_m)} | {P_(e, 'mrg_vs_none')} | {D_(e, 'mrg_vs_rand', fmt_m)} | {P_(e, 'mrg_vs_rand')} |")
md.append("")
md.append(f"不能检验的格子：{'；'.join(untest)}。原因：constant 题 q0 = q1，没有“差”（差为 0 的 step 就是 copy-last）；"
          "constant 矩阵三行是三个不同的数，没有以 q1 开头的上下文行。const → copy、copy → const 两格里 copy-last 就是正确答案（= 答案 那一列）；"
          "dist3 → prog 一格里 ctx-succ 也全是正确答案。\n")

# ---- table 2
md.append("## 2. 完整指纹：top-1 落在哪一类（互斥份额）\n")
md.append(f"每行是一个条件在一类题上的份额，加起来 100%；“正确”不参与互斥归类，单列。随机头是三组的平均。(自己) 是向量注入自己那条规则的题。"
          f"每个份额的 Wilson 95% 区间在 JSON 里，半宽在 n = 181–200 时不超过 {100 * hw(150, 250):.0f} 个百分点，n = 68–76 时不超过 {100 * hw(1, 149):.0f} 个百分点。\n")
for n in MODELS:
    md.append(f"### {n}\n")
    md.append("| 题（n） | 条件 | 正确 | copy-last | copy-first | step | ctx-succ | in-ctx | other digit | non-digit |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in RULES:
        if r not in SHARES[n]:
            continue
        for c, e in SHARES[n][r].items():
            own = " (自己)" if c == f"fv:{r}" else ""
            md.append(f"| {VN[r]}（{e['n']}） | {CN(c)}{own} | {pct(e['hit']['answer']['rate'])} | " +
                      " | ".join(pct(e["shares"][k]["rate"]) for k in CATS) + " |")
    md.append("")

# ---- table 3 (appendix, English)
md.append("## 3. Appendix table: what v_dist3 pushes\n")
md.append("Held-out items solved in full context, corrupted context, α = 1. Shares of the top-1 answer are exclusive (first match in column order, "
          "copy-last → non-digit; they sum to 100%); *Correct* is listed separately. in-ctx is split into digits shown unchanged in cells 1–2 of the two "
          "context rows (\"visible context digits\") and digits that are only a third cell of a context row (third cells are shuffled across the prompt's "
          "eight context rows). The last column is the share of items whose top-1 answer is the ctx-succ lookup (second cell of the context row that starts "
          "with q1), over the items where such a row exists, with a 95% interval (Wilson; bootstrap for random heads). Random heads: mean of three "
          "random 10-head vectors (not run on copy items).\n")
md.append("| Model | Items (n) | Condition | Correct | copy-last | copy-first | step | ctx-succ | in-ctx, cells 1–2 | in-ctx, 3rd cell only | other digit | non-digit | Top-1 = lookup, where defined |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
RN = {"constant": "constant", "progression": "progression", "arithmetic": "arithmetic", "copy": "copy", "distribute_three": "dist3 (own)"}
for n in MODELS:
    for r in ("constant", "progression", "arithmetic", "copy", "distribute_three"):
        if r not in DATA[n]:
            continue
        for c, lab in (("fv:distribute_three", "v_dist3"), ("none", "none"), ("random", "random heads")):
            if c not in SHARES[n][r]:
                continue
            e = SHARES[n][r][c]
            h = e["hit"]["ctx_succ"]
            last = "undefined (no row starts with q1)" if not h["n_def"] else f"{fmt_r(h)} (n = {h['n_def']})"
            md.append(f"| {n} | {RN[r]} ({e['n']}) | {lab} | {pct(e['hit']['answer']['rate'])} | " +
                      " | ".join(pct(e["shares"][k]["rate"]) for k in EXCL) + f" | {last} |")
md.append("")
md.append("Checks behind this table: on every held-out dist3 item the dist3 answer equals the ctx-succ lookup — " +
          ", ".join(f"{n} {a}/{b}" for n, (a, b) in coinc.items()) +
          " (all items in the file; all of them are 3×3 Latin squares, `rpm_gen.predict` gives the stored answer on all of them, and all were solved in full "
          "context, so the solved subset is the same). On a 3×3 Latin square the rows are cyclic shifts of one order, so the row that starts with q1 continues "
          "with the missing value; it is also the only visible context digit outside the query row. On the other rules' items the two readings differ: ctx-succ is "
          "undefined on constant items, equals the correct answer on progression items (whenever defined), and is never the answer on copy items.\n")
s3e = lambda lab: span([e["vs_none"]["diff"] for _, e in s3[lab]], True).replace(" 到 ", " to ")
READING = (f"Reading: on the other rules' items v_dist3 moves the top-1 answer to a visible context digit that is missing from the query row (a digit in "
          f"cells 1–2 of r0 / r1 other than q0 and q1): {span([e['none']['rate'] for e in s1])}% without injection, {span([e['x']['rate'] for e in s1])}% with "
          f"v_dist3 ({len(s1)} model × rule cells, all Holm-adjusted p < 0.01; Section 4a). It does not single out the lookup digit: on copy items that offer "
          f"both the lookup digit and another visible context digit, its preference for the lookup changes by {span([e['vs_none']['diff'] for e in s2], True).replace(' 到 ', ' to ')} "
          f"points relative to no injection (n = {min(e['n'] for e in s2)}–{max(e['n'] for e in s2)} per model, none significant; Section 4b). On progression items it changes "
          f"accuracy by {s3e('answer_is_lookup')} points when the answer is the lookup digit, by {s3e('answer_in_c12_not_lookup')} points when the answer is "
          f"shown elsewhere in cells 1–2, and by {s3e('answer_not_in_c12')} points when it is not in cells 1–2 (3B–14B: Holm-adjusted p ≤ "
          f"{max(e['vs_none']['p_holm'] for e in s3_small):.3f}; 32B: same signs, " + ("significant" if s3_32_sig else "not significant") + "; Section 4c). "
          f"Among the visible context digits it most often gives the first cell of the first context row (r0c1: {span(pos_r0c1)}% vs {span(pos_none)}% without "
          "injection on copy and progression items; Section 4d). On dist3 items the visible context digit missing from the query row is unique and equals both "
          "the lookup and the answer, so there the two readings coincide.")
md.append(READING + "\n")

# ---- section 4: family S
md.append("## 4. dist3 向量推的是“可见上下文数字”（family S）\n")
md.append("### 4a. 推“上下文行前两格里有、查询行里没有的数字”\n")
md.append("n = 至少有一个可见上下文数字的题数（下一列是这类数字的平均个数）。命中 = top-1 是其中任何一个。\n")
md.append("| 规模 | 题 | n | 可见上下文数字（个） | v_dist3 | 不注入 | 随机头 | v_dist3 − 不注入 | p | v_dist3 − 随机头 | p |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|")
for n in MODELS:
    for e in SFAM[n]:
        if e["test"] == "S1":
            md.append(f"| {n} | {VN[e['target']]} | {e['n']} / {e['n_items']} | {e['mean_digits']:.2f} | {fmt_r(e['x'])} | {pct(e['none']['rate'])} | {R_(e, 'random')} | "
                      f"{D_(e, 'vs_none')} | {P_(e, 'vs_none')} | {D_(e, 'vs_rand')} | {P_(e, 'vs_rand')} |")
md.append("")
md.append("### 4b. copy 题：偏不偏向查表的那个数字\n")
md.append("只用既有查表数字（以 q1 开头的上下文行的第二格，不等于 q0、q1）、又有别的可见上下文数字的 copy 题（copy 题的查表数字从来不是正确答案）。"
          "偏好 = P(top-1 = 查表数字) − P(top-1 = 某一个别的可见上下文数字)（按个数平均），逐题配对比较 v_dist3 和不注入。如果 v_dist3 做的是查表，偏好差应当为正。\n")
md.append("| 规模 | n | 别的可见数字（个） | v_dist3：查表数字 | v_dist3：别的（每个） | 不注入：查表数字 | 不注入：别的（每个） | 偏好差（v_dist3 − 不注入） | p |")
md.append("|---|---|---|---|---|---|---|---|---|")
for n in MODELS:
    for e in SFAM[n]:
        if e["test"] == "S2":
            md.append(f"| {n} | {e['n']} | {e['mean_other_digits']:.2f} | {fmt_r(e['x_lookup'])} | {pct(e['x_other_per_digit'])} | {pct(e['none_lookup']['rate'])} | "
                      f"{pct(e['none_other_per_digit'])} | {fmt_d(e['vs_none'])} | {fmt_p(e['vs_none']['p_holm'])} |")
md.append("")
md.append("### 4c. progression 题：按答案出现在哪里拆开\n")
md.append("“查表位置” = 答案是以 q1 开头那一行的第二格；“前两格、非查表” = 答案出现在上下文行前两格，但不是查表位置（是某行的第一格）；“不在前两格” = 上下文行前两格里没有答案。"
          "查表的说法只预测第一组变好；“推可见上下文数字”预测前两组变好、第三组变差。v_prog 一列是 progression 自己的向量，作参考，不检验。\n")
md.append("| 规模 | 答案在哪 | n | v_dist3 | v_prog | 不注入 | 随机头 | v_dist3 − 不注入 | p | v_dist3 − 随机头 | p |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|")
SUBN = {"answer_is_lookup": "查表位置", "answer_in_c12_not_lookup": "前两格、非查表", "answer_not_in_c12": "不在前两格"}
for n in MODELS:
    for e in SFAM[n]:
        if e["test"] == "S3":
            vp = SPROG[n][e["subset"]]["fv:progression"]
            md.append(f"| {n} | {SUBN[e['subset']]} | {e['n']} | {fmt_r(e['x'])} | {pct(vp['rate'])} | {pct(e['none']['rate'])} | {pct(e['random']['rate'])} | "
                      f"{fmt_d(e['vs_none'])} | {fmt_p(e['vs_none']['p_holm'])} | {fmt_d(e['vs_rand'])} | {fmt_p(e['vs_rand']['p_holm'])} |")
md.append("")
md.append("### 4d. 选哪一个可见上下文数字（描述，不检验）\n")
md.append("位置按查询块里的显示：r0 / r1 = 只出现在这一行前两格的数字；r0c1 等 = 只出现在这一个格子的数字（constant 题每行前两格相同，所以只有 r0 / r1）。"
          "每格是“top-1 = 这个位置的数字”的比例，括号里是这个位置有合格数字的题数。\n")
md.append("| 规模 | 题 | 条件 | r0 | r1 | r0c1 | r0c2 | r1c1 | r1c2 |")
md.append("|---|---|---|---|---|---|---|---|---|")
for n in MODELS:
    for r in ("constant", "progression", "arithmetic", "copy"):
        if r not in POSD[n]:
            continue
        for c in ("fv:distribute_three", "none"):
            e = POSD[n][r][c]
            md.append(f"| {n} | {VN[r]} | {CN(c)} | " + " | ".join("—" if not e[k]["n"] else f"{pct(e[k]['rate'])} ({e[k]['n']})" for k in POS) + " |")
md.append("")
md.append(f"copy 和 progression 题上（四个规模），v_dist3 给得最多的都是 r0c1（第一条上下文行的第一个数）：{span(pos_r0c1)}%（不注入 {span(pos_none)}%），"
          f"其余三个格子 {span(pos_other)}%。\n")

# ---- section 5: visibility in rebuilt prompts
md.append("## 5. 其余答案在提示里出现在哪（按种子重建提示，描述）\n")
vis_n = {n: REB[n]["n_prompts"] for n in MODELS}
md.append("`stats_eval.py` 的题、示例矩阵和洗牌都来自 `random.Random(1000)`，这里不用模型按原顺序重建了每道题的打乱提示："
          f"重建出的查询矩阵和 items.csv.gz 逐题相同（{', '.join(f'{n} {v} 题' for n, v in vis_n.items())}），排在 v1 之后的第一道 v2 题也相同。"
          "下表只看不是 q0、q1、也不是可见上下文数字的 top-1 答案，按它在提示里显示的位置分：查询块里洗进来的第三格 / 只在示例矩阵里 / 提示里没有。\n")
md.append("| 规模 | 题 | 条件 | 这类答案合计 | 查询块的第三格 | 只在示例矩阵里 | 提示里没有 |")
md.append("|---|---|---|---|---|---|---|")
for n in MODELS:
    for r in RULES:
        if r not in VIS[n]:
            continue
        for c in ("none", "random", "fv:distribute_three"):
            if c not in VIS[n][r]:
                continue
            e = VIS[n][r][c]
            tot = sum(e[k]["rate"] for k in ("block_label", "shots_only", "not_shown"))
            md.append(f"| {n} | {VN[r]} | {CN(c)} | {pct(tot)} | {pct(e['block_label']['rate'])} | {pct(e['shots_only']['rate'])} | {pct(e['not_shown']['rate'])} |")
md.append("")
frac_shots = [VIS[n][r]["none"]["shots_only"]["rate"] / sum(VIS[n][r]["none"][k]["rate"] for k in ("block_label", "shots_only", "not_shown"))
              for n in MODELS for r in VIS[n]]
assert min(frac_shots) > 0.5
sh_none = {n: [VIS[n][r]["none"]["shots_only"]["rate"] for r in VIS[n]] for n in MODELS}
sh_d3 = {n: [VIS[n][r]["fv:distribute_three"]["shots_only"]["rate"] for r in VIS[n]] for n in MODELS}
assert all(np.mean(sh_d3[n]) < np.mean(sh_none[n]) for n in MODELS)
md.append(f"不注入时，这类答案里只在示例矩阵中出现的数字占多数（占这类答案的 {span(frac_shots)}%）。注入 v_dist3 后，“只在示例矩阵里”这一列从 "
          + "、".join(f"{n} {span(sh_none[n])}%" for n in MODELS) + " 降到 " + "、".join(f"{n} {span(sh_d3[n])}%" for n in MODELS) +
          "，平均降了 " + "、".join(f"{n} {100 * (np.mean(sh_none[n]) - np.mean(sh_d3[n])):.0f}" for n in MODELS) + " 个百分点。\n")

# ---- section 6: supplements
md.append("## 6. 补充\n")
md.append("### 6a. 32B：用更多 / 更好的头重建的 constant 向量（family H）\n")
md.append("`stats_eval_headsel`（F5 那次运行）：同一批留出题（矩阵逐题核对一致），这次运行自己的不注入和随机头作对照。AtP k=10 就是 fv:constant（F5 自检），只作描述。"
          "自己的题 = constant 留出题上的准确率。\n")
md.append("| 向量 | 自己的题 | 题 | n | copy-last | 不注入 | 随机头 | 向量 − 不注入 | p | 向量 − 随机头 | p |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|")
HVN = {"fvk:constant:atp10": "AtP k=10", "fvk:constant:atp80": "AtP k=80", "fvk:constant:exact10": "精确 CIE k=10", "fvk:constant:exact80": "精确 CIE k=80"}
for e in HFAM:
    md.append(f"| {HVN[e['vector']]} | {fmt_r(HOWN[e['vector']]['own_constant_acc'])} | {VN[e['target']]} | {e['n']} | {fmt_r(e['x'])} | {pct(e['none']['rate'])} | "
              f"{R_(e, 'random')} | {D_(e, 'vs_none')} | {P_(e, 'vs_none')} | {D_(e, 'vs_rand')} | {P_(e, 'vs_rand')} |")
md.append("")
md.append("### 6b. arithmetic 向量推不推 q0+q1（描述）\n")
md.append("只用 q0+q1 ≤ 9 的题；差是百分点和 bootstrap 95% 区间。arithmetic 题上 q0+q1 就是正确答案。\n")
md.append("| 规模 | 题 | n | v_arith 答 q0+q1 | 不注入 | 差 |")
md.append("|---|---|---|---|---|---|")
for n in ARI:
    for r, e in ARI[n].items():
        md.append(f"| {n} | {VN[r]} | {e['n_def']} | {fmt_r(e['x'])} | {pct(e['none']['rate'])} | {fmt_d(e['diff_vs_none'])} |")
md.append("")

# ---- section 7: structure and checks
md.append("## 7. 题目结构和自检\n")
md.append("只数分析用的题（完整上下文答对）。ctx-succ 和 step 的“= 答案”说明这一类在这类题上和正确答案重合多少。\n")
md.append("| 规模 | 题 | n（答对 / 全部） | ctx-succ 有定义 | 其中 = 答案 | 两行都以 q1 开头 | step 有定义 | 其中 = 答案 | 答案在上下文前两格 | 可见上下文数字（平均个数） |")
md.append("|---|---|---|---|---|---|---|---|---|---|")
for n in MODELS:
    for r in RULES:
        if r not in STRUCT[n]:
            continue
        a, s_ = STRUCT[n][r]["all"], STRUCT[n][r]["solved"]
        md.append(f"| {n} | {VN[r]} | {s_['n']} / {a['n']} | {s_['succ_defined']} | {s_['succ_eq_answer']} | {s_['succ_two_rows']} | {s_['step_defined']} | "
                  f"{s_['step_eq_answer']} | {s_['answer_in_c12']} | {s_['mean_c12']:.2f} |")
md.append("")
md.append(f"- dist3 答案 = ctx-succ：{', '.join(f'{n} {a}/{b}' for n, (a, b) in coinc.items())}（文件里的全部 dist3 题；它们都在完整上下文里答对了）。"
          "全部是 3×3 拉丁方，`rpm_gen.predict` 也全部给出存的答案。")
md.append(f"- 和 `stats/stats.json`（F1）逐一相等的准确率：{len(chk)} 个（规模, 规则）× 不注入 / 自己的向量 / 随机头。")
md.append(f"- 重建提示：四个规模的查询矩阵逐题相同，查询块里每行前两格和查询行都与矩阵串一致（脚本里断言）。")
md.append(f"- 32B headsel 运行：v1 的全部题和主运行逐题相同；答对的题也相同（{', '.join(f'{VN[r]} {a}/{b}' for r, (a, b, c) in H_SOLVED.items())}）。")
md.append("")

open(os.path.join(out, "op_fingerprint.md"), "w").write("\n".join(md) + "\n")


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


J["summary_zh"] = SUMMARY
J["reading_en_appendix"] = READING
json.dump(clean(J), open(os.path.join(out, "op_fingerprint.json"), "w"), indent=1, ensure_ascii=False)
print("\n".join(md))
