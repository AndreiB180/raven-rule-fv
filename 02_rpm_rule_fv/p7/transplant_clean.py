"""P7 transplant_clean (11/09): leakage-robustness of the rule-transplant results (transplant2.py, Webb Fig. 2d items).

The 100 dist3|prog ambiguous items per scale come from a space of only 36 matrices (33-35 distinct per scale), and some
of these matrices were also query or example (shot) matrices of the prompts that built the vectors. This script flags
every item and re-reports the main transplant numbers on subsets without that overlap. No model, no GPU.

Replays (same draws as the original scripts, checked against the first test prompt saved in every scale's config.json)
  rule_fv.py  seed 0   dist3 train / valid query matrices and the K=2 shots of their prompts (head means: train;
                       CIE and injection layer: valid)  -> v_dist3, its heads, mean_d3 (used by add_dist3 and swap)
  prog_succ.py seed 1  per-d progression train / valid queries and shots -> v_prog,d, its heads (add_prog, swap)
Flags per item; each is a property of the item's 3x3 matrix, so a matrix is wholly in or out of a subset
  dist3_query   the item's matrix (with the answer cell) is a dist3 train/valid query matrix of rule_fv.py
  dist3_shot    the item's matrix is a solved example matrix in a dist3 train/valid prompt of rule_fv.py
  prog_query    the item's matrix is a progression train/valid query matrix of prog_succ.py (any d)
  prog_shot     the item's matrix is an example matrix in a prog_succ.py train/valid prompt
  prog_query / prog_shot are 0 by construction (a distribute-three Latin square never obeys progression in every row);
  the script checks this instead of assuming it.
  Row level (supplementary): the item's progression completion [a+d, a+2d, a+3d] as the completed query row / a shot
  row / a context row of prog_succ.py train/valid prompts, and the item's Latin square up to row order among the dist3
  train/valid queries / shots. Train/valid membership is a superset of the prompts actually used (head means use the
  first 100 train prompts the model solved, CIE the first 50 / 40 valid ones); per-item correctness was not saved.
Subsets: all; no dist3 query overlap; no dist3 query-or-shot overlap; no overlap of any kind (none of the four flags).
Statistics (stats_analysis.py conventions where they apply)
  rates       outcome = transplant_items.csv's `follow` equals the target answer; 95% matrix-clustered percentile
              bootstrap (2000 resamples of the subset's distinct matrices, statistic = summed successes / summed items;
              the same draws for every condition of one model x subset). A rate of exactly 0 (or 1) gets the
              matrix-level Wilson bound instead: 0 successes in m matrices -> upper bound Z^2 / (m + Z^2).
  contrasts   intervention vs its control on the same items: paired difference with the same cluster bootstrap;
              matrix-level exact sign test (per matrix the mean paired difference over its items; matrices with
              difference 0 dropped); Holm within each model over 4 contrasts x the distinct subsets (12 tests).
              The item-level exact McNemar of stats_tables.md table A (ignores the clustering) is stored too.
  flagged vs clean  difference of rates, stratified cluster bootstrap (matrices resampled within each group), also
              within |d| = 1 only (every transplant matrix that was a dist3 query is |d| = 1); descriptive, no test.
usage: python -I -B p7/transplant_clean.py [results dir] [out dir]   (defaults: ../results, ../stats/p7)
"""
import json
import os
import random
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import rpm_gen as G  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "stats", "p7")
os.makedirs(OUT, exist_ok=True)
SIZES = [("3B", "."), ("7B", "Qwen2.5-7B"), ("14B", "Qwen2.5-14B"), ("32B", "Qwen2.5-32B")]
DS = [-2, -1, 1, 2]
Z = 1.959963984540054
B = 2000
key = lambda m: tuple(map(tuple, m))
rowset = lambda m: frozenset(map(tuple, m))
mstr = lambda m: "|".join("".join(map(str, r)) for r in m)
checks = []


def check(cond, msg):
    if not cond:
        raise SystemExit("check failed: " + msg)
    checks.append(msg)


# ---------- statistics helpers (copied from stats_analysis.py) ----------
def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    den = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / den
    h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return n10, n01, p


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def fmt_p(p):
    return "< 0.001" if p < 1e-3 else f"{p:.3f}"


# ---------- 1. replay the extraction data ----------
def replay_v1(a):
    """rule_fv.py's data generation (rules in order, up to distribute_three): {rule: {split: [(matrix, shots, prompts)]}}."""
    rng = random.Random(a["seed"])
    ALL = G.RULES + ["copy"]
    new_item = lambda r: G.gen_copy_item(rng) if r == "copy" else G.gen_item(r, rng)
    shot_matrix = lambda r: G.gen_copy_item(rng)["matrix"] if r == "copy" else G.gen_matrix(r, rng)
    pool = {r: [shot_matrix(r) for _ in range(300)] for r in ALL}
    data = {}
    for r in ALL:
        data[r] = {}
        for s in ("train", "valid", "test"):
            data[r][s] = []
            for _ in range(a[f"n_{s}"]):
                it = new_item(r)
                shots = rng.sample(pool[r], a["K"])
                data[r][s].append((it["matrix"], shots, [G.build_prompt(it, shots, v, rng) for v in ("full", "corrupted", "zero")]))
        if r == "distribute_three":
            return data


def replay_v2(a):
    """prog_succ.py's progression data (as prog_resplit.orig_v2_progression): {d: {split: [(matrix, shots, prompts)]}}."""
    rng = random.Random(a["seed"])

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

    data = {}
    for d in DS:
        data[d] = {}
        for s in ("train", "valid", "test"):
            data[d][s] = []
            for _ in range(a[f"n_{s}"]):
                it = prog_item(d)
                shots = [prog_matrix(d) for _ in range(a["K"])]
                it = dict(it, d=d)
                data[d][s].append((it["matrix"], shots, [G.build_prompt(it, shots, v, rng) for v in ("full", "corrupted", "zero")]))
    return data


DATA_KEYS = ("seed", "K", "n_train", "n_valid", "n_test")
cfg1 = {n: json.load(open(os.path.join(RES, sub, "v1_K2", "config.json"))) for n, sub in SIZES}
cfg2 = {n: json.load(open(os.path.join(RES, sub, "v2_prog_succ", "config.json"))) for n, sub in SIZES}
a1, a2 = cfg1["3B"]["args"], cfg2["3B"]["args"]
for n, _ in SIZES:
    check(all(cfg1[n]["args"][k] == a1[k] for k in DATA_KEYS), f"{n}: rule_fv.py data args equal 3B's")
    check(all(cfg2[n]["args"][k] == a2[k] for k in DATA_KEYS), f"{n}: prog_succ.py data args equal 3B's")
check(a1["seed"] == 0 and a2["seed"] == 1, "rule_fv.py seed 0, prog_succ.py seed 1")
v1 = replay_v1(a1)
v2 = replay_v2(a2)
for n, _ in SIZES:
    for r in ("constant", "progression", "distribute_three"):
        ex, (m, _, pr) = cfg1[n]["example"][r], v1[r]["test"][0]
        check(ex["matrix"] == m and [ex["full"], ex["corrupted"], ex["zero"]] == pr, f"{n}: rule_fv.py replay = saved first {r} test prompt")
    for d in DS:
        ex, (m, _, pr) = cfg2[n]["example"][f"prog:{d:+d}"], v2[d]["test"][0]
        check(ex["matrix"] == m and [ex["full"], ex["corrupted"], ex["zero"]] == pr, f"{n}: prog_succ.py replay = saved first prog:{d:+d} test prompt")

D3Q, D3S, D3Q_rs, D3S_rs, D3Q_split = Counter(), Counter(), Counter(), Counter(), {}
for s in ("train", "valid"):
    for m, shots, _ in v1["distribute_three"][s]:
        D3Q[key(m)] += 1
        D3Q_rs[rowset(m)] += 1
        D3Q_split.setdefault(key(m), set()).add(s)
        for sh in shots:
            D3S[key(sh)] += 1
            D3S_rs[rowset(sh)] += 1
PQ, PS, PQ_row, PS_row, PC_row = Counter(), Counter(), Counter(), Counter(), Counter()
for d in DS:
    for s in ("train", "valid"):
        for m, shots, _ in v2[d][s]:
            PQ[key(m)] += 1
            PQ_row[tuple(m[2])] += 1
            for r in m[:2]:
                PC_row[tuple(r)] += 1
            for sh in shots:
                PS[key(sh)] += 1
                for r in sh:
                    PS_row[tuple(r)] += 1
check(all(G.matrix_rules([list(r) for r in m]) == ["progression"] for m in list(PQ) + list(PS)),
      "every prog_succ.py train/valid query and shot matrix obeys progression only")
prog_rows = {(s, s + d, s + 2 * d) for d in DS for s in range(G.LO, G.HI + 1) if G.ok(s + 2 * d)}
extraction = {
    "dist3_trainvalid_prompts": sum(len(v1["distribute_three"][s]) for s in ("train", "valid")),
    "dist3_query_matrices_distinct": len(D3Q), "dist3_shot_matrices_distinct": len(D3S),
    "prog_trainvalid_prompts": sum(len(v2[d][s]) for d in DS for s in ("train", "valid")),
    "prog_query_matrices_distinct": len(PQ), "prog_shot_matrices_distinct": len(PS),
    "prog_rows_possible": len(prog_rows), "prog_rows_as_completed_query_row": len(set(PQ_row) & prog_rows),
    "prog_rows_in_shots": len(set(PS_row) & prog_rows), "prog_rows_as_context_row": len(set(PC_row) & prog_rows)}

# ---------- 2. the stimulus space of transplant2.py's items ----------
space = []
for d in DS:
    for a in range(G.LO, G.HI + 1):
        if not all(G.ok(a + k * d) for k in range(4)):
            continue
        q = [a + d, a + 2 * d, a]
        others = [q[1:] + q[:1], q[2:] + q[:2]]
        for o in (others, others[::-1]):
            m = o + [q]
            if G.make_item("distribute_three", m, alt="progression") is not None:
                space.append(m)
SPACE_KEYS = {key(m) for m in space}
check(len(SPACE_KEYS) == len(space), "transplant matrix space enumerated without duplicates")
check(all(G.matrix_rules(m) == ["distribute_three"] for m in space), "every possible transplant matrix obeys distribute_three only (so never a progression matrix)")
space_info = {"n_matrices": len(space),
              "in_dist3_query": sum(key(m) in D3Q for m in space), "in_dist3_shot": sum(key(m) in D3S for m in space),
              "in_dist3_query_or_shot": sum(key(m) in D3Q or key(m) in D3S for m in space),
              "in_prog_query_or_shot": sum(key(m) in PQ or key(m) in PS for m in space),
              "latin_square_seen_up_to_row_order": sum(rowset(m) in D3Q_rs or rowset(m) in D3S_rs for m in space),
              "matrices": {mstr(m): {"dist3_query_n": D3Q[key(m)], "dist3_shot_n": D3S[key(m)]} for m in space}}

# ---------- 3. conditions, contrasts, subsets ----------
# (id, context, intervention, alpha, target answer, Chinese label, role)
CONDS = [
    ("d3_a2", "corrupted", "add_dist3", 2.0, "dist3", "置灰 +dist3 α=2 → 答 dist3", "main"),
    ("pr_a3", "corrupted", "add_prog", 3.0, "prog", "置灰 +prog α=3 → 答 prog", "main"),
    ("swap_a0", "full_K2", "swap", 0.0, "prog", "完整 K=2 头内容替换 α=0 → 答 prog", "main"),
    ("swap_a05", "full_K2", "swap", 0.5, "prog", "完整 K=2 头内容替换 α=0.5 → 答 prog", "main"),
    ("swap_a2", "full_K2", "swap", 2.0, "prog", "完整 K=2 头内容替换 α=2 → 答 prog", "main"),
    ("const_a2", "full_K2", "swap_const", 2.0, "prog", "对照：同组头换 const α=2 → 答 prog", "control"),
    ("rand_a2", "full_K2", "swap_rand", 2.0, "prog", "对照：随机头换 prog α=2 → 答 prog", "control"),
    ("rnd_a3", "corrupted", "random", 3.0, "prog", "对照：置灰 随机方向 α=3 → 答 prog", "control"),
    ("rnd_a2_d3", "corrupted", "random", 2.0, "dist3", "补充对照：置灰 随机方向 α=2 → 答 dist3", "extra"),
    ("none_cor_d3", "corrupted", "none", 0.0, "dist3", "基线：置灰 不干预 → 答 dist3", "extra"),
    ("none_cor_pr", "corrupted", "none", 0.0, "prog", "基线：置灰 不干预 → 答 prog", "extra"),
    ("none_k2_pr", "full_K2", "none", 0.0, "prog", "基线：完整 K=2 不干预 → 答 prog", "extra"),
]
CLAB = {c[0]: c[5] for c in CONDS}
# (id, intervention cond, control cond, label in stats.json table A, Chinese label)
CONTRASTS = [
    ("C1", "pr_a3", "rnd_a3", "greyed prog vs random", "置灰 +prog α=3 − 随机方向 α=3（答 prog）"),
    ("C2", "swap_a2", "const_a2", "K2 swap vs swap_const", "头内容替换 α=2 − 同组头换 const（答 prog）"),
    ("C3", "swap_a2", "rand_a2", "K2 swap vs swap_rand", "头内容替换 α=2 − 随机头换 prog（答 prog）"),
    ("C4", "d3_a2", "rnd_a2_d3", "greyed dist3 vs random", "置灰 +dist3 α=2 − 随机方向 α=2（答 dist3）"),
]
SUBSETS = [("all", "全部"), ("no_d3q", "去掉 dist3 查询重叠"), ("no_d3qs", "去掉 dist3 查询或示例重叠"),
           ("no_any", "无任何重叠（四个标记都没有）")]


def clustered(K_, N_, idx):
    """Ratio estimator over resampled matrices: K_, N_ per matrix, idx (B x m) resampled matrix indices."""
    return K_[idx].sum(1) / N_[idx].sum(1)


def rate_entry(y, mi, m, idx):
    k, n = int(y.sum()), len(y)
    K_ = np.bincount(mi, weights=y, minlength=m)
    N_ = np.bincount(mi, minlength=m).astype(float)
    e = {"k": k, "n": n, "m": m, "rate": k / n, "wilson_item": list(wilson(k, n))}
    if k == 0 or k == n:
        e["degenerate"] = True
        w = wilson(0 if k == 0 else m, m)
        e["matrix_wilson_bound"] = w[2] if k == 0 else w[1]
        e["ci_cluster"] = [k / n, k / n]
    else:
        e["degenerate"] = False
        bs = clustered(K_, N_, idx)
        e["ci_cluster"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    e["matrices_with_success"] = int((K_ > 0).sum())
    return e


def contrast_entry(ya, yb, mi, m, idx):
    dlt = ya - yb
    D_ = np.bincount(mi, weights=dlt, minlength=m)
    N_ = np.bincount(mi, minlength=m).astype(float)
    bs = clustered(D_, N_, idx)
    dm = D_ / N_
    pos, neg = int((dm > 0).sum()), int((dm < 0).sum())
    p = stats.binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0
    n10, n01, pm = mcnemar(ya, yb)
    return {"diff": float(dlt.mean()), "ci_cluster": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "matrices_pos": pos, "matrices_neg": neg, "matrices_zero": int(m - pos - neg), "p_sign_matrix": float(p),
            "item_mcnemar": {"n10": n10, "n01": n01, "p_exact": float(pm)}}


J_A = json.load(open(os.path.join(ROOT, "stats", "stats.json")))
R = {}
for si, (name, sub) in enumerate(SIZES):
    d_ = os.path.join(RES, sub, "v2_transplant")
    items = json.load(open(os.path.join(d_, "items.json")))["items"]
    t = pd.read_csv(os.path.join(d_, "transplant_items.csv"), dtype={"top": str})
    n_it = len(items)
    check(n_it == 100 and sorted(t.item.unique()) == list(range(n_it)), f"{name}: 100 items in items.json and transplant_items.csv")
    f2 = np.where(t.top == t.a_prog.astype(str), "prog", np.where(t.top == t.a_dist3.astype(str), "dist3", "other"))
    check(bool((f2 == t.follow).all()), f"{name}: `follow` = top-1 digit vs a_prog / a_dist3")
    meta = t.groupby("item")[["d", "a_dist3", "a_prog"]].first()
    rows, mats, bad = [], [], []
    for n, it in enumerate(items):
        m, d, a = it["matrix"], it["d"], it["a_d3"]
        if not (m[2] == [a + d, a + 2 * d, a] and it["a_pr"] == a + 3 * d and key(m) in SPACE_KEYS
                and meta.loc[n, "d"] == d and meta.loc[n, "a_dist3"] == a and meta.loc[n, "a_prog"] == it["a_pr"]):
            bad.append(n)
        blocks = it["ctx"]["full_K2"].split("\n\n")
        own = [[[int(x.strip("[]")) for x in row.split()] for row in b.split("\n")] for b in blocks[:-1]]
        prow = (m[2][0], m[2][1], it["a_pr"])
        rows.append({"item": n, "matrix": mstr(m), "d": d, "a_dist3": a, "a_prog": it["a_pr"],
                     "dist3_query": key(m) in D3Q, "dist3_shot": key(m) in D3S, "prog_query": key(m) in PQ, "prog_shot": key(m) in PS,
                     "dist3_query_n": D3Q[key(m)], "dist3_query_splits": sorted(D3Q_split.get(key(m), [])), "dist3_shot_n": D3S[key(m)],
                     "row_prog_completed_query_n": PQ_row[prow], "row_prog_shot_n": PS_row[prow], "row_prog_context_n": PC_row[prow],
                     "row_dist3_square_query_n": D3Q_rs[rowset(m)], "row_dist3_square_shot_n": D3S_rs[rowset(m)],
                     "own_prompt_shot_same_square": any(rowset(s) == rowset(m) for s in own),
                     "own_prompt_shot_same_matrix": any(key(s) == key(m) for s in own)})
        mats.append(mstr(m))
    check(not bad, f"{name}: every item's query row is (a+d, a+2d) with answers a / a+3d, its matrix is in the {len(space)}-matrix space, "
                   "and items.json agrees with transplant_items.csv (d, a_dist3, a_prog)")
    fl = pd.DataFrame(rows)
    flag_q, flag_s = fl.dist3_query.to_numpy(), fl.dist3_shot.to_numpy()
    flag_pq, flag_ps = fl.prog_query.to_numpy(), fl.prog_shot.to_numpy()
    check(not flag_pq.any() and not flag_ps.any(), f"{name}: no item matrix is a progression query or shot matrix (computed)")
    masks = {"all": np.ones(n_it, bool), "no_d3q": ~flag_q, "no_d3qs": ~(flag_q | flag_s), "no_any": ~(flag_q | flag_s | flag_pq | flag_ps)}
    row_any = (fl.row_prog_completed_query_n > 0) | (fl.row_prog_shot_n > 0) | (fl.row_dist3_square_query_n + fl.row_dist3_square_shot_n > 0)
    mats = np.array(mats)
    # outcomes per condition, indexed by item
    Y = {}
    for cid, ctx, iv, al, tgt, _, _ in CONDS:
        g = t[(t.context == ctx) & (t.intervention == iv) & np.isclose(t.alpha, al)].set_index("item").sort_index()
        check(list(g.index) == list(range(n_it)), f"{name}: {cid} has one row per item")
        Y[cid] = (g.follow == tgt).to_numpy().astype(float)
    # item sets of the subsets; identical sets share one entry
    distinct, same_as = [], {}
    for sid, _ in SUBSETS:
        prev = [p for p in distinct if np.array_equal(masks[p], masks[sid])]
        same_as[sid] = prev[0] if prev else sid
        if not prev:
            distinct.append(sid)
    E = {"n_items": n_it, "n_matrices": int(len(set(mats))), "subset_same_as": same_as, "subsets": {}}
    for ui, (sid, _) in enumerate(SUBSETS):
        if same_as[sid] != sid:                       # identical item set: same numbers, same bootstrap draws
            E["subsets"][sid] = E["subsets"][same_as[sid]]
            continue
        msk = masks[sid]
        U = sorted(set(mats[msk]))
        mi = np.searchsorted(np.array(U), mats[msk])
        idx = np.random.default_rng(1000 * si + ui).integers(0, len(U), (B, len(U)))
        S = {"n": int(msk.sum()), "m": len(U), "items": [int(i) for i in np.where(msk)[0]], "rates": {}, "contrasts": {}}
        for cid, *_ in CONDS:
            S["rates"][cid] = rate_entry(Y[cid][msk], mi, len(U), idx)
        for kid, ca, cb, _, _ in CONTRASTS:
            S["contrasts"][kid] = contrast_entry(Y[ca][msk], Y[cb][msk], mi, len(U), idx)
        E["subsets"][sid] = S
    # Holm within model: 4 contrasts x distinct subsets
    fam = [(sid, kid) for sid in distinct for kid, *_ in CONTRASTS]
    adj = holm([E["subsets"][sid]["contrasts"][kid]["p_sign_matrix"] for sid, kid in fam])
    for (sid, kid), q in zip(fam, adj):
        E["subsets"][sid]["contrasts"][kid]["p_holm"] = float(q)
    E["holm_family"] = {"n_tests": len(fam), "tests": [f"{sid}:{kid}" for sid, kid in fam]}
    # cross-check the 'all' subset with stats.json (table A of stats_tables.md)
    for kid, ca, cb, labA, _ in CONTRASTS:
        A = J_A[f"transplant_{name}"][labA]
        s_ = E["subsets"]["all"]
        ok = (abs(A["a"][0] - s_["rates"][ca]["rate"]) < 1e-12 and abs(A["b"][0] - s_["rates"][cb]["rate"]) < 1e-12
              and A["n10"] == s_["contrasts"][kid]["item_mcnemar"]["n10"] and A["n01"] == s_["contrasts"][kid]["item_mcnemar"]["n01"])
        check(ok, f"{name}: all-items {kid} reproduces stats.json table A ({labA})")
    # d composition of the subsets (the d = +-2 items differ in difficulty for some interventions)
    dd = fl.d.to_numpy()
    for sid, _ in SUBSETS:
        E["subsets"][sid]["n_by_d"] = {f"{d:+d}": int((masks[sid] & (dd == d)).sum()) for d in DS}
    # flagged vs clean (stratified cluster bootstrap); every transplant matrix that was a dist3 query is |d| = 1, so the
    # comparison is also given within |d| = 1
    d1 = np.abs(dd) == 1
    groups = {"dist3_query": flag_q, "not_dist3_query": ~flag_q, "dist3_query_or_shot": flag_q | flag_s, "clean": ~(flag_q | flag_s)}
    groups.update({g + "|d1": m_ & d1 for g, m_ in list(groups.items())})
    FvC, gi = {}, {}
    for j, (gname, gm) in enumerate(groups.items()):
        U = sorted(set(mats[gm]))
        gi[gname] = (gm, np.searchsorted(np.array(U), mats[gm]), len(U), np.random.default_rng(5000 + 10 * si + j).integers(0, len(U), (B, len(U))))
    for cid, *_ in CONDS:
        e = {}
        for gname, (gm, mi, m, idx) in gi.items():
            y = Y[cid][gm]
            e[gname] = {"k": int(y.sum()), "n": int(gm.sum()), "m": m, "rate": float(y.mean())}
        for lab, ga, gb in (("query_minus_rest", "dist3_query", "not_dist3_query"), ("flagged_minus_clean", "dist3_query_or_shot", "clean"),
                            ("query_minus_rest|d1", "dist3_query|d1", "not_dist3_query|d1"), ("flagged_minus_clean|d1", "dist3_query_or_shot|d1", "clean|d1")):
            (ma, mia, m_a, ia), (mb, mib, m_b, ib) = gi[ga], gi[gb]
            ya, yb = Y[cid][ma], Y[cid][mb]
            bs = clustered(np.bincount(mia, weights=ya, minlength=m_a), np.bincount(mia, minlength=m_a).astype(float), ia) - \
                clustered(np.bincount(mib, weights=yb, minlength=m_b), np.bincount(mib, minlength=m_b).astype(float), ib)
            e[lab] = {"diff": float(ya.mean() - yb.mean()), "ci_cluster": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        FvC[cid] = e
    E["flagged_vs_clean"] = FvC
    E["by_d"] = {cid: {f"{d:+d}": {"k": int(Y[cid][dd == d].sum()), "n": int((dd == d).sum()), "rate": float(Y[cid][dd == d].mean())} for d in DS}
                 for cid, *_ in CONDS}
    E["query_flagged_all_absd1"] = bool(d1[flag_q].all())
    own_items = [int(i) for i in fl.item[fl.own_prompt_shot_same_square]]
    E["own_prompt_items_outcomes"] = {i: {cid: int(Y[cid][i]) for cid, *_ in CONDS} for i in own_items}
    E["flags"] = {
        "dist3_query": {"items": int(flag_q.sum()), "matrices": int(len(set(mats[flag_q])))},
        "dist3_shot": {"items": int(flag_s.sum()), "matrices": int(len(set(mats[flag_s])))},
        "dist3_query_and_shot": {"items": int((flag_q & flag_s).sum()), "matrices": int(len(set(mats[flag_q & flag_s])))},
        "dist3_query_or_shot": {"items": int((flag_q | flag_s).sum()), "matrices": int(len(set(mats[flag_q | flag_s])))},
        "prog_query": {"items": int(flag_pq.sum()), "matrices": int(len(set(mats[flag_pq])))},
        "prog_shot": {"items": int(flag_ps.sum()), "matrices": int(len(set(mats[flag_ps])))},
        "row_prog_completed_query": {"items": int((fl.row_prog_completed_query_n > 0).sum()), "min_count": int(fl.row_prog_completed_query_n.min()),
                                     "max_count": int(fl.row_prog_completed_query_n.max())},
        "row_prog_shot": {"items": int((fl.row_prog_shot_n > 0).sum()), "min_count": int(fl.row_prog_shot_n.min()), "max_count": int(fl.row_prog_shot_n.max())},
        "row_prog_context": {"items": int((fl.row_prog_context_n > 0).sum()), "min_count": int(fl.row_prog_context_n.min())},
        "row_dist3_square": {"items": int(((fl.row_dist3_square_query_n + fl.row_dist3_square_shot_n) > 0).sum()),
                             "items_via_query": int((fl.row_dist3_square_query_n > 0).sum()),
                             "min_count": int((fl.row_dist3_square_query_n + fl.row_dist3_square_shot_n).min())},
        "no_row_level_exposure": int((~row_any).sum()),
        "own_prompt_shot_same_square": [int(i) for i in fl.item[fl.own_prompt_shot_same_square]],
        "own_prompt_shot_same_matrix": [int(i) for i in fl.item[fl.own_prompt_shot_same_matrix]],
        "dist3_query_matrices": sorted(set(mats[flag_q])), "dist3_shot_matrices": sorted(set(mats[flag_s]))}
    E["item_flags"] = fl.to_dict(orient="records")
    E["items_source"] = os.path.relpath(os.path.join(d_, "items.json"), ROOT)
    R[name] = E
same_items_14_32 = R["14B"]["item_flags"] == R["32B"]["item_flags"]


# ---------- 4. markdown ----------
def pc(x):
    return f"{100 * x:.0f}%"


def sg(x):
    """signed percentage points; '0' for values that round to zero"""
    s = f"{100 * x:+.0f}"
    return "0" if s in ("+0", "-0") else s


def cell(e):
    if e["degenerate"]:
        side = "上限" if e["k"] == 0 else "下限"
        return f"{pc(e['rate'])}（{e['k']}/{e['n']}），矩阵级 Wilson {side} {pc(e['matrix_wilson_bound'])}"
    lo, hi = e["ci_cluster"]
    return f"{pc(e['rate'])} [{100 * lo:.0f}, {100 * hi:.0f}]（{e['k']}/{e['n']}）"


def dci(e):
    lo, hi = e["ci_cluster"]
    if abs(hi - lo) < 1e-12:
        return f"{sg(e['diff'])}（区间退化）"
    return f"{sg(e['diff'])} [{sg(lo)}, {sg(hi)}]"


def dcell(e):
    return f"{dci(e)}；矩阵 {e['matrices_pos']} 正 / {e['matrices_neg']} 负 / {e['matrices_zero']} 平；p {fmt_p(e['p_holm'])}"


def rng_(vals, f=str):
    lo, hi = min(vals), max(vals)
    return f(lo) if f(lo) == f(hi) else f"{f(lo)}–{f(hi)}"


names = [n for n, _ in SIZES]
sub_cols = ["all", "no_d3q", "no_d3qs"]
merged = all(R[n]["subset_same_as"]["no_any"] == "no_d3qs" for n in names)
r_ = lambda n, s, c: R[n]["subsets"][s]["rates"][c]
per = lambda c: " / ".join(f"{100 * r_(n, 'all', c)['rate']:.0f}→{100 * r_(n, 'no_d3qs', c)['rate']:.0f}" for n in names) + "%"
MAIN = ["d3_a2", "pr_a3", "swap_a0", "swap_a05", "swap_a2"]
max_change = max(abs(r_(n, s, c)["rate"] - r_(n, "all", c)["rate"]) for n in names for s in ("no_d3q", "no_d3qs") for c in MAIN)
zero_ctrl = all(r_(n, s, c)["k"] == 0 for n in names for s in sub_cols for c in ("const_a2", "rand_a2"))
maxp = {n: max(R[n]["subsets"][s]["contrasts"][k]["p_holm"] for s in sub_cols for k, *_ in CONTRASTS) for n in names}
n_neg = sum(R[n]["subsets"][s]["contrasts"][k]["matrices_neg"] for n in names for s in sub_cols for k, *_ in CONTRASTS)
fq = [R[n]["flags"]["dist3_query"] for n in names]
fs = [R[n]["flags"]["dist3_shot"] for n in names]
fqs = [R[n]["flags"]["dist3_query_or_shot"] for n in names]
cl = [R[n]["subsets"]["no_d3qs"] for n in names]
fvc = {n: R[n]["flagged_vs_clean"]["d3_a2"] for n in names}
rowq = (min(R[n]["flags"]["row_prog_completed_query"]["min_count"] for n in names), max(R[n]["flags"]["row_prog_completed_query"]["max_count"] for n in names))
rows_ = (min(R[n]["flags"]["row_prog_shot"]["min_count"] for n in names), max(R[n]["flags"]["row_prog_shot"]["max_count"] for n in names))
sq_min = min(R[n]["flags"]["row_dist3_square"]["min_count"] for n in names)
no_row = [R[n]["flags"]["no_row_level_exposure"] for n in names]
md = ["# 规则移植的泄漏稳健性（P7 transplant_clean，11/09）", ""]
# section-4 intervals that exclude 0 (96 descriptive intervals, no multiplicity correction)
SHOW4 = ("d3_a2", "pr_a3", "swap_a0", "swap_a05", "swap_a2", "rnd_a3")
CMP4 = {"query_minus_rest": "查询重叠 − 其余", "query_minus_rest|d1": "查询重叠 − 其余（|d|=1）",
        "flagged_minus_clean": "查询或示例重叠 − 无重叠", "flagged_minus_clean|d1": "查询或示例重叠 − 无重叠（|d|=1）"}
excl = [(n, c, k, R[n]["flagged_vs_clean"][c][k]) for n in names for c in SHOW4 for k in CMP4
        if R[n]["flagged_vs_clean"][c][k]["ci_cluster"][0] > 0 or R[n]["flagged_vs_clean"][c][k]["ci_cluster"][1] < 0]
n_int4 = len(names) * len(SHOW4) * len(CMP4)
sw0 = R["3B"]["flagged_vs_clean"]["swap_a0"]
pr3 = R["3B"]["flagged_vs_clean"]["pr_a3"]
rn32 = R["32B"]["flagged_vs_clean"]["rnd_a3"]
md += [
    f"1. 按原种子重放了 `rule_fv.py`（seed 0）和 `prog_succ.py`（seed 1）的提取数据，和四个规模 `config.json` 里存的第一道测试题逐字一致。"
    f"每个规模 100 题来自 {rng_([R[n]['n_matrices'] for n in names])} 个不同矩阵（这类题一共只有 {len(space)} 个矩阵）；"
    f"其中 {rng_([f['matrices'] for f in fqs])} 个矩阵、{rng_([f['items'] for f in fqs])} 题和 dist3 的 train / valid 重叠："
    f"当过查询矩阵的 {rng_([f['matrices'] for f in fq])} 个矩阵（{rng_([f['items'] for f in fq])} 题），当过示例的 {rng_([f['matrices'] for f in fs])} 个矩阵（{rng_([f['items'] for f in fs])} 题）。"
    f"progression 的查询 / 示例重叠按矩阵算四个规模都是 0 题（dist3 拉丁方最多只有一行是 progression 行），"
    f"所以“无任何重叠”和“无 dist3 查询或示例重叠”是同一批题：{rng_([c['n'] for c in cl])} 题，{rng_([c['m'] for c in cl])} 个矩阵。",
    f"2. 主要数字，全部 → 无任何重叠（3B / 7B / 14B / 32B）：置灰 +dist3 α=2 答 dist3 {per('d3_a2')}；置灰 +prog α=3 答 prog {per('pr_a3')}；"
    f"完整 K=2 头内容替换 α=2 {per('swap_a2')}，α=0.5 {per('swap_a05')}，α=0 {per('swap_a0')}。"
    f"两个去重叠子集和全部题相比，这五个比例变化最大 {100 * max_change:.0f} 个百分点。",
    (f"3. 两个头替换对照（同组头换 const、随机头换 prog，α=2）在每个规模、每个子集都是 0 题答 prog，" if zero_ctrl else "3. 头替换对照不全是 0（见第 2 节），") +
    f"按矩阵算的 Wilson 95% 上限是 {rng_([r_(n, 'all', 'const_a2')['matrix_wilson_bound'] for n in names], pc)}（全部，{rng_([R[n]['subsets']['all']['m'] for n in names])} 个矩阵）、"
    f"{rng_([r_(n, 'no_d3qs', 'const_a2')['matrix_wilson_bound'] for n in names], pc)}（无任何重叠，{rng_([c['m'] for c in cl])} 个矩阵）；置灰随机方向 α=3 答 prog {per('rnd_a3')}。"
    + ("四组“干预 − 对照”在三个不同子集上都显著" if max(maxp.values()) < 0.05 else "四组“干预 − 对照”不是在每个子集都显著")
    + "（以矩阵为单位的精确符号检验，每个模型 12 个检验做 Holm 校正，各模型最大的校正后 p 是 " + " / ".join(f"{maxp[n]:.2g}" for n in names) + "）"
    + (f"，没有一个矩阵的配对差为负。" if n_neg == 0 else f"，配对差为负的矩阵共 {n_neg} 个。"),
    f"4. 有重叠 vs 无重叠（第 4 节，描述性）：置灰 +dist3 α=2 答 dist3，有 dist3 查询或示例重叠的题对无重叠的题是 "
    + " / ".join(f"{pc(fvc[n]['dist3_query_or_shot']['rate'])} 对 {pc(fvc[n]['clean']['rate'])}" for n in names)
    + "，差 " + " / ".join(dci(fvc[n]["flagged_minus_clean"]) for n in names) + " 个百分点。"
    f"只当过查询矩阵的那几个矩阵上，3B 的头内容替换 α=0 {'高一些' if sw0['query_minus_rest']['diff'] > 0 else '低一些'}"
    f"（{pc(sw0['dist3_query']['rate'])} 对 {pc(sw0['not_dist3_query']['rate'])}，只看 |d|=1 差 {dci(sw0['query_minus_rest|d1'])}）；"
    f"用不到 dist3 数据的两个读数在这两组题之间也有差（3B 置灰 +prog α=3 {dci(pr3['query_minus_rest'])}，32B 置灰随机方向 α=3 {dci(rn32['query_minus_rest'])}）。"
    f"第 4 节 {n_int4} 个区间没有做多重比较校正，不含 0 的 {len(excl)} 个。",
    f"5. 按行算的重叠在这批题上排除不了：每道题的 progression 补全行 [a+d, a+2d, a+3d] 在 progression 的 train / valid 里当过 {rowq[0]}–{rowq[1]} 次补全后的查询行"
    f"（{extraction['prog_rows_possible']} 种 progression 行全部用到），每道题的拉丁方（不管行序）在 dist3 的 train / valid 里至少出现过 {sq_min} 次；"
    f"按行完全干净的题四个规模分别是 {' / '.join(map(str, no_row))} 题。",
    "",
]
md.append("## 1. 怎么标记\n")
md.append(f"- 重放：`rule_fv.py` seed {a1['seed']}（每条规则 train {a1['n_train']} / valid {a1['n_valid']} / test {a1['n_test']}，K={a1['K']}）和 `prog_succ.py` seed {a2['seed']}"
          f"（每个 d train {a2['n_train']} / valid {a2['n_valid']} / test {a2['n_test']}，K={a2['K']}，示例和查询同 d），抽样顺序和原脚本相同，不需要模型。"
          f"四个规模的 `v1_K2/config.json`、`v2_prog_succ/config.json` 数据参数相同，重放出的第一道测试题（constant、progression、dist3，以及 prog:±1/±2）和每个文件里存的逐字一致。")
md.append(f"- dist3 的提取数据：train / valid 共 {extraction['dist3_trainvalid_prompts']} 个提示，{extraction['dist3_query_matrices_distinct']} 个不同的查询矩阵，"
          f"示例里出现过 {extraction['dist3_shot_matrices_distinct']} 个不同矩阵。头均值用 train，CIE 和注入层用 valid（`add_dist3` 的向量、`swap` 里的 dist3 头和 dist3 均值都来自这里）。"
          f"progression：{extraction['prog_trainvalid_prompts']} 个提示，{extraction['prog_query_matrices_distinct']} 个不同的查询矩阵，示例里 {extraction['prog_shot_matrices_distinct']} 个"
          f"（`add_prog` 的 v_prog,d、它的注入层和 `swap` 的 progression 头来自这里）。")
md.append("- 四个标记都按整个 3×3 矩阵（含答案格）比对，同一个矩阵的题要么都在子集里，要么都不在：dist3 查询重叠 = 题目矩阵是 dist3 的某道 train / valid 查询矩阵；"
          "dist3 示例重叠 = 题目矩阵在某个 dist3 train / valid 提示里当过示例；progression 的两个标记同理，对 `prog_succ.py` 的 train / valid。")
md.append(f"- 这类题（查询行 (a+d, a+2d)，dist3 答 a，progression 答 a+3d）一共只有 {len(space)} 个矩阵：其中 {space_info['in_dist3_query']} 个当过 dist3 查询矩阵，"
          f"{space_info['in_dist3_shot']} 个当过示例，合计 {space_info['in_dist3_query_or_shot']} 个；当过 progression 查询或示例的 {space_info['in_prog_query_or_shot']} 个。"
          "progression 矩阵的三行都是同一个 d 的 progression 行，dist3 拉丁方最多只有一行是，两者不可能是同一个矩阵（脚本里也逐个比对过）。")
md.append("- train / valid 是实际用到的提示的超集：头均值只用 train 里模型答对的前 100 题，CIE 用 valid 里答对的前 50 题（progression 40 题），逐题对错没有保存，所以按 train / valid 全集标记，偏严。\n")
md.append("| 规模 | 题 / 矩阵 | dist3 查询重叠：题（矩阵） | dist3 示例重叠 | 两者都有 | 查询或示例 | progression 查询 / 示例（矩阵级） | 按行：progression 查询行 / 示例行 | 按行：同一拉丁方（不管行序） |")
md.append("|---|---|---|---|---|---|---|---|---|")
for n in names:
    f = R[n]["flags"]
    q = lambda k: f"{f[k]['items']}（{f[k]['matrices']}）"
    md.append(f"| {n} | {R[n]['n_items']} / {R[n]['n_matrices']} | {q('dist3_query')} | {q('dist3_shot')} | {q('dist3_query_and_shot')} | {q('dist3_query_or_shot')} | "
              f"{f['prog_query']['items']} / {f['prog_shot']['items']} | {f['row_prog_completed_query']['items']} / {f['row_prog_shot']['items']} | {f['row_dist3_square']['items']} |")
md.append("")
md.append("子集大小：题（矩阵；其中 d=±2 的题）\n")
md.append("| 规模 | " + " | ".join(lab for _, lab in SUBSETS) + " |")
md.append("|---|" + "---|" * len(SUBSETS))
for n in names:
    S_ = R[n]["subsets"]
    md.append(f"| {n} | " + " | ".join(f"{S_[s]['n']}（{S_[s]['m']}；{S_[s]['n_by_d']['-2'] + S_[s]['n_by_d']['+2']}）" for s, _ in SUBSETS) + " |")
md.append("")
md.append(("“无任何重叠”和“去掉 dist3 查询或示例重叠”在四个规模上逐题相同（progression 的矩阵级标记全是 0），下面的表把这两列合成一列。" if merged else "") +
          ("14B 和 32B 用的是同一批 100 题（`items.json` 相同），标记也相同。" if same_items_14_32 else "") +
          f"按行算：每道题的 progression 补全行 [a+d, a+2d, a+3d] 在 progression 的 train / valid 里当过 {rowq[0]}–{rowq[1]} 次补全后的查询行，"
          f"在示例里出现过 {rows_[0]}–{rows_[1]} 次（{extraction['prog_rows_possible']} 种 progression 行全部出现过）；每道题的拉丁方（不管行序）在 dist3 的 train / valid 查询或示例里至少出现过 "
          f"{sq_min} 次。按行完全干净的题：{' / '.join(map(str, no_row))}（3B / 7B / 14B / 32B）。\n")
own = {n: R[n]["own_prompt_items_outcomes"] for n in names if R[n]["own_prompt_items_outcomes"]}
for n, oc in own.items():
    its_ = list(oc)
    sub_ok = all(i in R[n]["subsets"]["no_d3qs"]["items"] for i in its_)
    md.append(f"另外，{n} 的第 {', '.join(map(str, its_))} 题：题目自己提示里的 2 个 dist3 示例之一是同一个拉丁方换了行序（矩阵不同），完整上下文里 dist3 答案 a 那一行直接写在示例里。"
              f"这是 `transplant2.py` 抽示例时碰上的，和向量的提取数据无关，不算进四个标记{'（这几题在“无任何重叠”子集里）' if sub_ok else ''}。它们的结果："
              + "；".join(f"{CLAB[c].split(' → ')[0]} {sum(oc[i][c] for i in its_)}/{len(its_)}" for c in MAIN) + "。\n")
md.append("## 2. 主要数字：四个子集\n")
md.append(f"比例是答目标答案（a 或 a+3d）的题所占比例。[ ] 是按矩阵聚类的 bootstrap 95% 区间（{B} 次，每次有放回地抽这个子集里的不同矩阵，带上它们的全部题）。"
          "比例正好是 0 或 100% 时 bootstrap 区间退化成一个点，改给按矩阵算的 Wilson 95% 界：把每个矩阵当一次观测，m 个矩阵 0 次成功时上限 = 1.96² / (m + 1.96²)，全成功时下限对称。"
          "“对照”“基线”行是读数参照；“补充对照”是表 A 里 +dist3 的配对对照。\n")
for n in names:
    S_ = R[n]["subsets"]
    hdr = [f"全部（{S_['all']['n']} 题 / {S_['all']['m']} 个矩阵）", f"去掉 dist3 查询重叠（{S_['no_d3q']['n']} / {S_['no_d3q']['m']}）",
           f"去掉 dist3 查询或示例重叠{' = 无任何重叠' if merged else ''}（{S_['no_d3qs']['n']} / {S_['no_d3qs']['m']}）"]
    cols = sub_cols if merged else sub_cols + ["no_any"]
    if not merged:
        hdr.append(f"无任何重叠（{S_['no_any']['n']} / {S_['no_any']['m']}）")
    md.append(f"### {n}\n")
    md.append("| 条件 | " + " | ".join(hdr) + " |")
    md.append("|---|" + "---|" * len(hdr))
    for cid, *_ in CONDS:
        md.append(f"| {CLAB[cid]} | " + " | ".join(cell(S_[s]["rates"][cid]) for s in cols) + " |")
    md.append("")
md.append("## 3. 干预 − 对照（同一批题配对）\n")
md.append(f"差是百分点，[ ] 是按矩阵聚类的 bootstrap 95% 区间（和第 2 节同一组重抽样；两边都是 0 或 100% 时区间退化，看矩阵数和 p）。"
          "“矩阵 a 正 / b 负 / c 平”是按矩阵平均的配对差为正 / 负 / 0 的矩阵数。"
          f"p 是矩阵级精确符号检验（去掉差为 0 的矩阵），每个模型内部 4 组对比 × {len(sub_cols)} 个不同子集 = {R[names[0]]['holm_family']['n_tests']} 个检验一起做 Holm 校正，表里是校正后的 p。"
          "表 A 的逐题 McNemar 把同一矩阵的几道题当成独立的，这里以矩阵为单位；逐题 McNemar 的数存在 json 里。\n")
md.append("| 规模 | 对比 | 全部 | 去掉 dist3 查询重叠 | 去掉 dist3 查询或示例重叠" + (" = 无任何重叠" if merged else "") + " |")
md.append("|---|---|---|---|---|")
for n in names:
    for kid, ca, cb, _, lab in CONTRASTS:
        md.append(f"| {n} | {lab} | " + " | ".join(dcell(R[n]["subsets"][s]["contrasts"][kid]) for s in sub_cols) + " |")
md.append("")
md.append("## 4. 有重叠的题 vs 没有重叠的题\n")
gm = lambda g: rng_([R[n]["flagged_vs_clean"]["d3_a2"][g]["m"] for n in names])
md.append("同一个规模内把题分成两组比较。差 = 有重叠 − 没有重叠（百分点），[ ] 是分层的矩阵聚类 bootstrap 95% 区间（两组各自有放回地抽矩阵），只作描述，没有做检验。"
          f"dist3 查询重叠的题只来自 {gm('dist3_query')} 个矩阵，这一组的区间偏窄。"
          + ("当过 dist3 查询矩阵的移植矩阵全是 |d|=1，而 d=±2 的题在一些干预下难得多（例如 3B 置灰 +prog α=3 在 d=−2 的题上是 "
             f"{pc(R['3B']['by_d']['pr_a3']['-2']['rate'])}，{R['3B']['by_d']['pr_a3']['-2']['k']}/{R['3B']['by_d']['pr_a3']['-2']['n']}），"
             "所以每种比较另给一列只看 |d|=1 的题的差。\n" if all(R[n]["query_flagged_all_absd1"] for n in names) else "\n"))
md.append("| 规模 | 条件 | dist3 查询重叠的题 | 其余的题 | 差 | 只看 \\|d\\|=1 的差 | dist3 查询或示例重叠的题 | 无重叠的题 | 差 | 只看 \\|d\\|=1 的差 |")
md.append("|---|---|---|---|---|---|---|---|---|---|")
for n in names:
    for cid in ("d3_a2", "pr_a3", "swap_a0", "swap_a05", "swap_a2", "rnd_a3"):
        e = R[n]["flagged_vs_clean"][cid]
        g = lambda k: f"{pc(e[k]['rate'])}（{e[k]['k']}/{e[k]['n']}）"
        md.append(f"| {n} | {CLAB[cid]} | {g('dist3_query')} | {g('not_dist3_query')} | {dci(e['query_minus_rest'])} | {dci(e['query_minus_rest|d1'])} | "
                  f"{g('dist3_query_or_shot')} | {g('clean')} | {dci(e['flagged_minus_clean'])} | {dci(e['flagged_minus_clean|d1'])} |")
md.append("")
md.append("两个头替换对照（同组头换 const、随机头换 prog，α=2）在各组里都是 0 题，没有列出。\n")
dci1 = lambda e: f"{100 * e['diff']:+.1f} [{100 * e['ci_cluster'][0]:+.1f}, {100 * e['ci_cluster'][1]:+.1f}]"
md.append(f"上表 {n_int4} 个区间里不含 0 的（{len(excl)} 个，保留一位小数）：" + "；".join(f"{n} {CLAB[c].split(' → ')[0]}，{CMP4[k]} {dci1(e)}" for n, c, k, e in excl) + "。\n")
md.append("## 5. 说明\n")
md.append("- `add_prog` 和置灰随机方向只用 progression 的向量和它的注入层（随机方向取 |v_prog,d| 的范数），它们的提取数据里没有 dist3 矩阵；"
          "dist3 的标记直接关系到 `add_dist3` 和 `swap`（`swap` 的头集合含 dist3 的 10 个头，α>0 时替换值里减去 dist3 均值）。")
md.append("- `swap` 和 `swap_rand` 用的 progression 均值是 `transplant2.py` 在抽题之前自己生成的 progression 提示上算的（seed 3，提示条数取决于模型答对多少，这里没有重放）。"
          "这些提示里只有 progression 矩阵，按矩阵算不可能和题目重叠。")
md.append("- 3B、7B 各是一批题，14B 和 32B 是同一批；规模之间的差别同时包含题目的差别。")
md.append("- 逐题标记（矩阵、d、四个标记、按行的出现次数）在 json 的 `per_scale.<规模>.item_flags`；各干预按 d 拆开的比例在 `per_scale.<规模>.by_d`。"
          "全部题的比例和逐题 McNemar 的不一致数和 `stats/stats.json`（表 A）逐项核对过，一致。")
open(os.path.join(OUT, "transplant_clean.md"), "w").write("\n".join(md) + "\n")


# ---------- 5. json ----------
def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else float(x)
    return x


out = {"about": {"script": "p7/transplant_clean.py", "date": "2026-11-09",
                 "outcome": "share of items whose top-1 token is the target answer (transplant_items.csv `follow`)",
                 "flags": "matrix level (whole 3x3 matrix incl. answer cell) vs rule_fv.py seed 0 dist3 train/valid queries and shots, "
                          "prog_succ.py seed 1 progression train/valid queries and shots; row-level exposure stored as counts",
                 "ci": f"matrix-clustered percentile bootstrap, {B} resamples of distinct matrices (ratio estimator); exact 0 or 1 -> matrix-level Wilson bound",
                 "tests": "matrix-level exact sign test on per-matrix mean paired differences; Holm within model over 4 contrasts x distinct subsets",
                 "bootstrap_seeds": "numpy default_rng(1000*scale_index + subset_index) for subsets, default_rng(5000 + 10*scale_index + group) for flagged-vs-clean"},
       "checks": checks, "extraction_data": extraction, "space": space_info,
       "conditions": {c[0]: {"context": c[1], "intervention": c[2], "alpha": c[3], "target": c[4], "label": c[5], "role": c[6]} for c in CONDS},
       "contrasts": {k[0]: {"a": k[1], "b": k[2], "table_A_label": k[3], "label": k[4]} for k in CONTRASTS},
       "subsets": {s: lab for s, lab in SUBSETS}, "same_items_14B_32B": same_items_14_32,
       "section4_intervals": {"n": n_int4, "excluding_0": [{"scale": n, "cond": c, "comparison": k, **e} for n, c, k, e in excl]},
       "per_scale": R}
json.dump(clean(out), open(os.path.join(OUT, "transplant_clean.json"), "w"), indent=1, ensure_ascii=False)
print("\n".join(md))
print(f"\n{len(checks)} checks passed; wrote {OUT}/transplant_clean.md and .json")
