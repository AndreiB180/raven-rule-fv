"""Section G (p7, 11/09): query-row-only ("zero-shot") baselines next to full and corrupted context.

    python -I p7/zero_shot_table.py [results dir] [out dir]        defaults: ../results, ../stats/p7

Sources: behaviour summaries of the ORIGINAL runs (no model, no GPU, no network).
  v1  results/<size>/v1_K2/behavior.csv         rule_fv.py, K=2, seed 0: 200 test items per task, shots of mixed d
  v2  results/<size>/v2_prog_succ/behavior.csv  prog_succ.py, K=2, seed 1: 120 test items per prog:d / plus:k task;
                                                progression shots share the query's d
  K   results/behavior/behavior.csv             behavior.py on 3B, K = 0 / 1 / 2 / 4, seed 0, its own 200 items per task
Conditions: full = context as generated; corrupted = third cells of all context rows shuffled until no context row obeys
the rule (Todd-style shuffled labels; items whose shuffle fails are dropped); zero = the query row alone, "[q0] [q1] [".
Every number is the mean over ALL items of the original test split (top-1 token = answer digit). Nothing here is
filtered by full-context correctness, and these are not the held-out items of section F (stats_eval.py has no
query-row-only condition).

rule_fv.py / prog_succ.py stored accuracies only. n and the items are rebuilt from the scripts' seeds with rpm_gen
(generation never touches the model); the rebuild must reproduce every run's config.json example (matrix, answer,
all three prompts) and make acc * n an integer, otherwise the script stops. behavior.py stored n; its rebuild must
reproduce all 45 stored n.

Derived numbers (labelled as such in the tables): the zero prompt depends on the query row only and decoding is
greedy, so each distinct query row is either always right or always wrong. Which progression rows a model continues
correctly follows from v2's per-d counts (subset sums of the rebuilt row frequencies); that gives v1's zero accuracy
split by d and the query-row-only answer on the ambiguous items. Every derivation is checked against measured totals
that it did not use.

Statistics as in stats_analysis.py: Wilson 95% intervals; Newcombe hybrid-score interval for the two independent 3B
item draws. The only hypothesis test is the exact two-sided binomial test of dist3's zero accuracy against 1/7; Holm
within each model over that model's tests of this kind (3B: the v1 split and the K-sweep's K=0 items; other sizes: one).
"""
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations, permutations, product

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.dont_write_bytecode = True                  # read-only on the project: no new __pycache__ entries
sys.path.insert(0, ROOT)
import rpm_gen as G  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "stats", "p7")
os.makedirs(OUT, exist_ok=True)
SIZES = [("3B", "."), ("7B", "Qwen2.5-7B"), ("14B", "Qwen2.5-14B"), ("32B", "Qwen2.5-32B")]
NAMES = [n for n, _ in SIZES]
ALL = G.RULES + ["copy"]
SHORT = {"constant": "const", "progression": "prog", "distribute_three": "dist3", "arithmetic": "arith", "copy": "copy"}
DS = [-2, -1, 1, 2]
CONDS = ("full", "corrupted", "zero")
CN = {"full": "完整", "corrupted": "打乱标签", "zero": "只看查询行"}
Z = 1.959963984540054


def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    den = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / den
    h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def newcombe(k1, n1, k2, n2):
    p1, l1, u1 = wilson(k1, n1)
    p2, l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def rec(k, n):
    p, lo, hi = wilson(k, n)
    return {"k": int(k), "n": int(n), "acc": float(p), "lo": float(lo), "hi": float(hi)}


def cell(e):
    return f"{100 * e['acc']:.1f} [{100 * e['lo']:.1f}, {100 * e['hi']:.1f}]"


def kn(acc, n, what):
    """Integer count behind a stored accuracy; refuses an n that does not fit."""
    k = int(round(acc * n))
    if abs(acc - k / n) > 1e-9:
        raise SystemExit(f"{what}: stored accuracy {acc!r} is not k/{n}; rebuilt n is wrong")
    return k


def fmt_p(p):
    return "< 0.001" if p < 1e-3 else f"{p:.3f}"


qrow = lambda m: (m[2][0], m[2][1])
dof = lambda row: row[1] - row[0]


# ---------- rebuild the original items (no model involved in generation) ----------
def rebuild_v1(a):
    """rule_fv.py: pool, then per task train / valid / test with prompts in that order (same draws)."""
    rng = random.Random(a["seed"])
    new_item = lambda r: G.gen_copy_item(rng) if r == "copy" else G.gen_item(r, rng)
    shot = lambda r: G.gen_copy_item(rng)["matrix"] if r == "copy" else G.gen_matrix(r, rng)
    pool = {r: [shot(r) for _ in range(300)] for r in ALL}
    test = {}
    for r in ALL:
        for split in ("train", "valid", "test"):
            for _ in range(a[f"n_{split}"]):
                it = dict(new_item(r))
                shots = rng.sample(pool[r], a["K"])
                for v in CONDS:
                    it[v] = G.build_prompt(it, shots, v, rng)
                if split == "test":
                    test.setdefault(r, []).append(it)
    return test


def rebuild_v2(a):
    """prog_succ.py: four prog:d tasks then four plus:k tasks, each train / valid / test."""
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

    def prog_prompts(it, d):
        shots = [prog_matrix(d) for _ in range(a["K"])]
        it = dict(it, d=d)
        for v in CONDS:
            it[v] = G.build_prompt(it, shots, v, rng)
        return it

    def plus_item(k):
        xs = [x for x in range(G.LO, G.HI + 1) if G.ok(x + k)]
        pick = rng.sample(xs, a["n_rows"] + 1)
        rows, q = [[x, x + k] for x in pick[:-1]], pick[-1]
        full = "\n".join(G.fmt_row(r) for r in rows) + f"\n[{q}] ["
        cor = None
        for _ in range(1000):
            labs = [r[1] for r in rows]
            rng.shuffle(labs)
            if all(x + k != y for (x, _), y in zip(rows, labs)):
                cor = "\n".join(G.fmt_row([x, y]) for (x, _), y in zip(rows, labs)) + f"\n[{q}] ["
                break
        return {"k": k, "q": q, "full": full, "corrupted": cor, "zero": f"[{q}] [", "answer": q + k}

    def split(make):
        return {s: [make() for _ in range(a[f"n_{s}"])] for s in ("train", "valid", "test")}

    tasks = {}
    for d in DS:
        tasks[f"prog:{d:+d}"] = split(lambda d=d: prog_prompts(prog_item(d), d))
    for k in DS:
        tasks[f"plus:{k:+d}"] = split(lambda k=k: plus_item(k))
    return {t: s["test"] for t, s in tasks.items()}


def rebuild_behavior(a):
    """behavior.py: pool, items, ambiguous items, then the K loop (draws shots per prompt); returns items and n."""
    rng = random.Random(a["seed"])
    pool = {r: [G.gen_matrix(r, rng) if r != "copy" else G.gen_copy_item(rng)["matrix"] for _ in range(300)] for r in ALL}
    items = {r: [G.gen_item(r, rng) if r != "copy" else G.gen_copy_item(rng) for _ in range(a["n"])] for r in ALL}
    amb = {pr: [G.gen_ambiguous(*pr, rng) for _ in range(a["n_amb"])] for pr in G.PAIRS}
    ns = {}
    for K in [int(k) for k in a["shots"].split(",")]:
        for r in ALL:
            for v in CONDS:
                if v == "zero" and K > 0:
                    continue
                ns[(K, r, v)] = sum(G.build_prompt(it, rng.sample(pool[r], K), v, rng) is not None for it in items[r])
        for (r, al), its in amb.items():
            for v in ("full", "zero"):
                if v == "zero" and K > 0:
                    continue
                for it in its:
                    G.build_prompt(it, rng.sample(pool[r], K), v, rng)
    return items, amb, ns


J = {"sources": {}, "checks": {}}
checks = []                                     # (description, result) lines for the md

# v1: same args at every size -> the same items; each size's saved example must be reproduced
cfg1 = {nm: json.load(open(os.path.join(RES, sub, "v1_K2", "config.json"))) for nm, sub in SIZES}
K1 = ("seed", "K", "n_train", "n_valid", "n_test")
a1 = {k: cfg1["3B"]["args"][k] for k in K1}
if any({k: c["args"][k] for k in K1} != a1 for c in cfg1.values()):
    raise SystemExit("v1 runs differ in seed / split sizes")
T1 = rebuild_v1(a1)
for nm, c in cfg1.items():
    for r in ALL:
        ex, it = c["example"][r], T1[r][0]
        if any(it[k] != ex[k] for k in ("matrix", "answer", "full", "corrupted", "zero")):
            raise SystemExit(f"v1 rebuild differs from {nm} config.json example for {r}")
cfg2 = {nm: json.load(open(os.path.join(RES, sub, "v2_prog_succ", "config.json"))) for nm, sub in SIZES}
K2 = ("seed", "K", "n_train", "n_valid", "n_test", "n_rows")
a2 = {k: cfg2["3B"]["args"][k] for k in K2}
if any({k: c["args"][k] for k in K2} != a2 for c in cfg2.values()):
    raise SystemExit("v2 runs differ in seed / split sizes")
T2 = rebuild_v2(a2)
for nm, c in cfg2.items():
    for t, its in T2.items():
        ex, it = c["example"][t], its[0]
        if any(it[k] != ex[k] for k in ("answer", "full", "corrupted", "zero")) or \
                (t.startswith("prog") and (it["matrix"] != ex["matrix"] or it["d"] != ex["d"])):
            raise SystemExit(f"v2 rebuild differs from {nm} config.json example for {t}")
aK = json.load(open(os.path.join(RES, "behavior", "behavior_args.json")))
behK = pd.read_csv(os.path.join(RES, "behavior", "behavior.csv"))
itemsK, ambK, nsK = rebuild_behavior(aK)
bad = [(K, r, v, n) for (K, r, v), n in nsK.items()
       if int(behK[(behK.K == K) & (behK.rule == r) & (behK.condition == v)].n.iloc[0]) != n]
if bad:
    raise SystemExit(f"behavior.py rebuild: n differs for {bad}")
checks.append(("按种子重建原题（不需要模型）",
               f"v1 五个任务、v2 八个任务的第一道测试题（矩阵、答案、三种提示）和四个规模各自 config.json 里存的逐字相同；"
               f"behavior.py 的 {len(nsK)} 个 n 全部复现。四个规模的 v1 / v2 参数和种子相同，所以四个规模用的是同一批测试题。"))
J["sources"] = {"v1": {"script": "rule_fv.py", "args": a1, "files": [os.path.join(sub, "v1_K2", "behavior.csv") for _, sub in SIZES]},
                "v2": {"script": "prog_succ.py", "args": a2, "files": [os.path.join(sub, "v2_prog_succ", "behavior.csv") for _, sub in SIZES]},
                "K_sweep_3B": {"script": "behavior.py", "args": aK, "file": "behavior/behavior.csv"},
                "note": "original test splits, every item counted (no filter by full-context correctness); n rebuilt from seeds"}

# possible query rows per task (what the zero prompt can be)
POSSIBLE = {"constant": {(a, a) for a in range(1, 10)},
            "progression": {(s, s + d) for d in DS for s in range(1, 10) if G.ok(s + 2 * d)},
            "distribute_three": {(x, y) for x in range(1, 10) for y in range(1, 10) if x != y},
            "arithmetic": {(x, y) for x in range(1, 10) for y in range(1, 10) if x + y <= 9},
            "copy": {(x, y) for x in range(1, 10) for y in range(1, 10) if x != y}}
for r in ALL:
    seen = {qrow(it["matrix"]) for it in T1[r]} | {qrow(it["matrix"]) for it in itemsK[r]}
    if not seen <= POSSIBLE[r]:
        raise SystemExit(f"{r}: query row outside the expected set")

# ---------- G1. v1: four sizes x five tasks x three conditions ----------
N1 = {r: {"full": len(T1[r]), "corrupted": sum(it["corrupted"] is not None for it in T1[r]), "zero": len(T1[r])} for r in ALL}
G1 = {}
for nm, sub in SIZES:
    b = pd.read_csv(os.path.join(RES, sub, "v1_K2", "behavior.csv")).set_index("rule")
    G1[nm] = {r: {v: rec(kn(float(b.loc[r, v]), N1[r][v], f"{nm} v1 {r} {v}"), N1[r][v]) for v in CONDS} for r in ALL}
distinct1 = {r: len({qrow(it["matrix"]) for it in T1[r]}) for r in ALL}
J["G1_v1"] = {"n": N1, "distinct_query_rows_in_test": distinct1, "possible_query_rows": {r: len(POSSIBLE[r]) for r in ALL},
              "acc": G1}

# ---------- G2. v2: progression by d, +k by k ----------
TASKS2 = [f"prog:{d:+d}" for d in DS] + [f"plus:{k:+d}" for k in DS]
N2 = {t: {"full": len(T2[t]), "corrupted": sum(bool(it["corrupted"]) for it in T2[t]), "zero": len(T2[t])} for t in TASKS2}
G2 = {}
for nm, sub in SIZES:
    b = pd.read_csv(os.path.join(RES, sub, "v2_prog_succ", "behavior.csv")).set_index("task")
    G2[nm] = {t: {v: rec(kn(float(b.loc[t, v]), N2[t][v], f"{nm} v2 {t} {v}"), N2[t][v]) for v in CONDS} for t in TASKS2}
zkey2 = lambda t, it: qrow(it["matrix"]) if t.startswith("prog") else it["q"]
cnt2 = {t: Counter(zkey2(t, it) for it in T2[t]) for t in TASKS2}
poss2 = {f"prog:{d:+d}": sorted(r for r in POSSIBLE["progression"] if dof(r) == d) for d in DS}
poss2.update({f"plus:{k:+d}": [x for x in range(1, 10) if G.ok(x + k)] for k in DS})
for t in TASKS2:
    if set(cnt2[t]) != set(poss2[t]):
        raise SystemExit(f"{t}: not every possible query row occurs in the v2 test split")


def subsets(counts, k):
    """Every set of query rows whose test-split frequencies add up to k correct items."""
    rows = sorted(counts)
    return [frozenset(S) for m in range(len(rows) + 1) for S in combinations(rows, m) if sum(counts[x] for x in S) == k]


def prog_generator_weights():
    """Probability of each progression query row under gen_item (v1): every loop draws d uniformly, then an ordered
    triple of distinct starts uniformly; rejected draws are redrawn, so accepted draws keep their per-loop weight."""
    w, rejected = Counter(), 0
    for d in DS:
        starts = [s for s in range(G.LO, G.HI + 1) if G.ok(s + 2 * d)]
        per = 0.25 / (len(starts) * (len(starts) - 1) * (len(starts) - 2))
        for ss in permutations(starts, 3):
            m = [[s, s + d, s + 2 * d] for s in ss]
            if G.matrix_rules(m) == ["progression"] and G.matrix_rules(m[:2]) == ["progression"] \
                    and len({tuple(r) for r in m}) == 3 and G.make_item("progression", m) is not None:
                w[qrow(m)] += per
            else:
                rejected += 1
    tot = sum(w.values())
    return {x: p / tot for x, p in w.items()}, rejected


PW, PREJ = prog_generator_weights()


# which zero prompts each size answers correctly: unique per task, or a few candidates
sol2 = {nm: {t: subsets(cnt2[t], G2[nm][t]["zero"]["k"]) for t in TASKS2} for nm in NAMES}
for nm in NAMES:
    for t in TASKS2:
        if not sol2[nm][t]:
            raise SystemExit(f"{nm} {t}: no set of query rows gives the stored zero count")

# ---------- G3. v1 progression zero accuracy by d (derived) and its checks ----------
cnt1 = Counter(qrow(it["matrix"]) for it in T1["progression"])
cntK = Counter(qrow(it["matrix"]) for it in itemsK["progression"])
n1_d = {d: sum(c for x, c in cnt1.items() if dof(x) == d) for d in DS}
G3, ROWS = {}, {}
for nm in NAMES:
    cands = [frozenset().union(*S) for S in product(*(sol2[nm][f"prog:{d:+d}"] for d in DS))]
    k_v1 = G1[nm]["progression"]["zero"]["k"]
    ok = [S for S in cands if sum(cnt1[x] for x in S) == k_v1]
    if len(ok) != 1:
        raise SystemExit(f"{nm}: {len(ok)} sets of progression rows fit v2 and v1 (expected exactly one)")
    S = ok[0]
    ROWS[nm] = S
    e = {"n_candidate_sets_from_v2": len(cands), "v1_total_used_to_choose": len(cands) > 1,
         "v1_total": {"predicted": int(sum(cnt1[x] for x in S)), "measured": k_v1},
         "rows_correct": {f"{d:+d}": sorted(map(list, (x for x in S if dof(x) == d))) for d in DS},
         "rows_possible": {f"{d:+d}": len(poss2[f"prog:{d:+d}"]) for d in DS},
         "by_d": {f"{d:+d}": rec(sum(cnt1[x] for x in S if dof(x) == d), n1_d[d]) for d in DS}}
    e["abs_d"] = {"1": rec(sum(cnt1[x] for x in S if abs(dof(x)) == 1), n1_d[-1] + n1_d[1]),
                  "2": rec(sum(cnt1[x] for x in S if abs(dof(x)) == 2), n1_d[-2] + n1_d[2])}
    # population value under gen_item (exact weights of every progression query row; see prog_generator_weights)
    e["generator_expectation"] = float(sum(p for x, p in PW.items() if x in S))
    e["generator_expectation_by_d"] = {f"{d:+d}": float(sum(p for x, p in PW.items() if x in S and dof(x) == d) /
                                                        sum(p for x, p in PW.items() if dof(x) == d)) for d in DS}
    G3[nm] = e
# independent 3B checks: the K-sweep's K=0 zero items and the ambiguous items whose query row is a progression row
k3 = ROWS["3B"]
rowK = behK[(behK.K == 0) & (behK.rule == "progression") & (behK.condition == "zero")].iloc[0]
kK = kn(float(rowK.acc), int(rowK.n), "K0 prog zero")
amb_meas = {}
for (r, al), col, lab in ((("progression", "arithmetic"), "acc", "上下文 prog、另一规则 arith：答 prog（= 上下文规则）"),
                          (("arithmetic", "progression"), "alt_rate", "上下文 arith、另一规则 prog：答 prog（= 另一规则）"),
                          (("distribute_three", "progression"), "alt_rate", "上下文 dist3、另一规则 prog（Webb 题）：答 a+3d（= 另一规则）")):
    row = behK[(behK.K == 0) & (behK.rule == f"{r}|{al}") & (behK.condition == "ambiguous_zero")].iloc[0]
    pred = sum(qrow(it["matrix"]) in k3 for it in ambK[(r, al)])
    amb_meas[f"{r}|{al}"] = {"label": lab, "predicted": int(pred), "measured": kn(float(row[col]), int(row.n), f"amb {r}|{al}"), "n": int(row.n)}
J["G3_v1_prog_zero_by_d_derived"] = {"n_by_d": {f"{d:+d}": n1_d[d] for d in DS}, "sizes": G3,
                                     "generator": {"rejected_draws": PREJ, "p_d": {f"{d:+d}": float(sum(p for x, p in PW.items() if dof(x) == d)) for d in DS},
                                                   "p_row": {f"{x[0]},{x[1]}": float(p) for x, p in sorted(PW.items())}},
                                     "check_3B_Ksweep_K0": {"predicted": int(sum(cntK[x] for x in k3)), "measured": kK},
                                     "check_3B_ambiguous_K0_zero": amb_meas}
J["G2_v2"] = {"n": N2, "acc": G2,
              "possible_query_rows": {t: len(poss2[t]) for t in TASKS2},
              "query_row_counts_in_test": {t: {(f"{x[0]},{x[1]}" if isinstance(x, tuple) else str(x)): c for x, c in sorted(cnt2[t].items())} for t in TASKS2},
              "zero_rows_correct": {nm: {t: (sorted(map(list, (x for x in ROWS[nm] if dof(x) == int(t.split(":")[1])))) if t.startswith("prog")
                                             else sorted(sol2[nm][t][0]) if len(sol2[nm][t]) == 1 else None) for t in TASKS2} for nm in NAMES}}
for nm in NAMES:
    J["G3_v1_prog_zero_by_d_derived"]["sizes"][nm]["v2_rows_per_task"] = {
        t: [sorted(map(list, s)) if t.startswith("prog") else sorted(s) for s in sol2[nm][t]] for t in TASKS2}

# ---------- G4. 3B, K = 0 / 1 / 2 / 4 ----------
G4 = {}
for _, row in behK[behK.rule.isin(ALL)].iterrows():
    G4.setdefault(row.rule, {}).setdefault(row.condition, {})[int(row.K)] = rec(kn(float(row.acc), int(row.n), "K sweep"), int(row.n))
J["G4_3B_K_sweep"] = G4
# replication: the two independent 3B draws (behavior.py K=2 vs rule_fv.py; zero: behavior.py K=0 vs rule_fv.py)
repl = {}
for r in ALL:
    for v in CONDS:
        a_ = G4[r][v][0 if v == "zero" else 2]
        b_ = G1["3B"][r][v]
        repl[f"{r}:{v}"] = {"behavior_py": a_, "rule_fv_py": b_, "diff_newcombe": [float(x) for x in newcombe(a_["k"], a_["n"], b_["k"], b_["n"])]}
J["checks"]["replication_3B_two_draws"] = repl
rd = [x["diff_newcombe"] for x in repl.values()]
n_excl = sum(lo > 0 or hi < 0 for _, lo, hi in rd)
imax = int(np.argmax([abs(x[0]) for x in rd]))
rk = list(repl)[imax].split(":")
checks.append(("3B 两次独立抽题（behavior.py 的 K=2 / K=0 和 rule_fv.py 的原测试集，各 200 题）",
               f"15 个格子（5 个任务 × 3 个条件）的差（behavior.py − rule_fv.py）在 {100 * min(x[0] for x in rd):+.1f} 到 {100 * max(x[0] for x in rd):+.1f} 个百分点之间，"
               f"绝对值最大的是 {SHORT[rk[0]]} {CN[rk[1]]}（{100 * rd[imax][0]:+.1f} [{100 * rd[imax][1]:+.1f}, {100 * rd[imax][2]:+.1f}]）；"
               f"两批题互相独立，用不配对的 Newcombe 95% 区间，不含 0 的有 {n_excl} 个。"))

# ---------- G5. ambiguous items with the query row alone ----------
G5 = {"measured_3B_K0": {}, "derived_transplant": {}}
T_ITEMS = {}
for pr in G.PAIRS:
    lab = f"{pr[0]}|{pr[1]}"
    z = behK[(behK.K == 0) & (behK.rule == lab) & (behK.condition == "ambiguous_zero")].iloc[0]
    f0 = behK[(behK.K == 0) & (behK.rule == lab) & (behK.condition == "ambiguous_full")].iloc[0]
    f2 = behK[(behK.K == 2) & (behK.rule == lab) & (behK.condition == "ambiguous_full")].iloc[0]
    G5["measured_3B_K0"][lab] = {nmx: {"rule": rec(kn(float(x.acc), int(x.n), lab), int(x.n)), "alt": rec(kn(float(x.alt_rate), int(x.n), lab), int(x.n))}
                                 for nmx, x in (("zero", z), ("full_K0", f0), ("full_K2", f2))}
for nm, sub in SIZES:
    tdir = os.path.join(RES, sub if sub != "." else "", "v2_transplant")
    its = json.load(open(os.path.join(tdir, "items.json")))["items"]
    for it in its:                                          # query row (a+d, a+2d): a progression row, answer a+3d
        q = qrow(it["matrix"])
        if q not in POSSIBLE["progression"] or q[1] + dof(q) != it["a_pr"] or dof(q) != it["d"]:
            raise SystemExit(f"{nm}: transplant item is not (a+d, a+2d | a+3d)")
    T_ITEMS[nm] = [it["matrix"] for it in its]
    ti = pd.read_csv(os.path.join(tdir, "transplant_items.csv"))
    none = ti[ti.intervention == "none"]
    G5["derived_transplant"][nm] = {
        "n": len(its), "query_row_only_a3d": rec(sum(qrow(it["matrix"]) in ROWS[nm] for it in its), len(its)),
        "d_counts": {f"{d:+d}": sum(it["d"] == d for it in its) for d in DS},
        "measured_no_intervention": {c: {"prog": rec(int((g.follow == "prog").sum()), len(g)), "dist3": rec(int((g.follow == "dist3").sum()), len(g))}
                                     for c, g in none.groupby("context")}}
same_items = {f"{x}={y}": T_ITEMS[x] == T_ITEMS[y] for x, y in combinations(NAMES, 2)}
G5["same_transplant_items"] = same_items
groups = []
for nm in NAMES:
    for g in groups:
        if T_ITEMS[g[0]] == T_ITEMS[nm]:
            g.append(nm)
            break
    else:
        groups.append([nm])
item_txt = "，".join(f"{' 和 '.join(g)} {'同一批' if len(g) > 1 else '一批'}" for g in groups)
J["G5_ambiguous"] = G5

# ---------- G6. claims ----------
pb, tests = {}, {}
for nm in NAMES:
    ps = [("v1", G1[nm]["distribute_three"]["zero"])]
    if nm == "3B":
        ps.append(("K_sweep_K0", G4["distribute_three"]["zero"][0]))
    raw = [stats.binomtest(e["k"], e["n"], 1 / 7).pvalue for _, e in ps]
    tests[nm] = {lab: {"k": e["k"], "n": e["n"], "p_exact": float(p), "p_holm": float(q)} for (lab, e), p, q in zip(ps, raw, holm(raw))}


def dist3_ceiling():
    """Exact query-row-only ceiling for dist3 under gen_item: enumerate every (base, shuffle) gen_matrix can draw."""
    cnt, rejected = Counter(), 0
    for base in permutations(range(G.LO, G.HI + 1), 3):
        b = list(base)
        shifts = [b, b[1:] + b[:1], b[2:] + b[:2]]
        for perm in permutations(range(3)):
            m = [shifts[i] for i in perm]
            if G.matrix_rules(m) == ["distribute_three"] and G.matrix_rules(m[:2]) == ["distribute_three"] \
                    and len({tuple(r) for r in m}) == 3 and G.make_item("distribute_three", m) is not None:
                cnt[tuple(m[2])] += 1
            else:
                rejected += 1
    byq = defaultdict(Counter)
    for (x, y, z), c in cnt.items():
        byq[(x, y)][z] += c
    tot = sum(cnt.values())
    return {"accepted_draws": tot, "rejected_draws": rejected, "query_rows": len(byq),
            "ceiling": sum(max(c.values()) for c in byq.values()) / tot,
            "answer_uniform_over_7_given_query_row": all(len(c) == 7 and len(set(c.values())) == 1 for c in byq.values())}


ceil3 = dist3_ceiling()
# corrupted dist3 prompts: does the query block still show the answer digit in its first two columns?
vis = []
for it in T1["distribute_three"]:
    rows = it["corrupted"].split("\n\n")[-1].split("\n")[:2]
    vis.append(it["answer"] in {int(x) for row in rows for x in re.findall(r"\[(\d)\]", row)[:2]})
J["G6_claims"] = {"dist3_vs_one_seventh": tests, "dist3_query_row_ceiling": ceil3,
                  "dist3_corrupted_answer_visible_in_first_two_columns": {"k": int(sum(vis)), "n": len(vis)}}
checks.append(("dist3 只看查询行的上限（枚举生成器）",
               f"gen_item 每次抽一个有序三元组和一种行顺序，共 {ceil3['accepted_draws'] + ceil3['rejected_draws']} 种，被拒 {ceil3['rejected_draws']} 种；"
               f"接受的 {ceil3['accepted_draws']} 种里有 {ceil3['query_rows']} 种查询行，"
               f"每种查询行的答案在剩下 7 个数字上{'均匀' if ceil3['answer_uniform_over_7_given_query_row'] else '不均匀'}，"
               f"只看查询行能达到的最高准确率 = {ceil3['ceiling']:.4f}（1/7 = {1 / 7:.4f}）。"))
checks.append(("dist3 打乱标签后，答案还看得见",
               f"打乱只换第三格；原测试集 {len(vis)} 道 dist3 题里，{sum(vis)} 道的查询矩阵两行上下文的前两列里仍有答案数字"
               "（两行循环移位的前两格合起来就是整个值集合）。所以 dist3 的打乱提示仍然带着值集合的信息。"))
srvA_same = {}
for nm, sub in SIZES:
    for run in ("v1_K2", "v2_prog_succ"):
        f_srvA = os.path.join(RES, "srvA_1108", f"Qwen2.5-{nm}", run, "behavior.csv")
        srvA_same[f"{nm}/{run}"] = (open(f_srvA, "rb").read() == open(os.path.join(RES, sub, run, "behavior.csv"), "rb").read()) if os.path.exists(f_srvA) else None
J["checks"]["srvA_behavior_identical"] = srvA_same
n_same = sum(v is True for v in srvA_same.values())
checks.append(("srvA 重跑", f"results/srvA_1108/Qwen2.5-<规模>/ 下 v1_K2、v2_prog_succ 的 behavior.csv 和本节读的 srv0 副本逐字节比较：{n_same} / {len(srvA_same)} 份相同"
               + ("。" if n_same == len(srvA_same) else "，不同或缺的：" + "、".join(k for k, v in srvA_same.items() if v is not True) + "。")))
checks.append(("算不出来的",
               "v1 的完整、打乱两个条件不能按 d 拆：rule_fv.py 只存了每个任务的平均数，没有逐题对错；这两种提示含示例矩阵和上下文行，"
               "答案不只由查询行决定，不跑模型重建不了（只看查询行能推算，见 G3）。四个规模用的是同一批题，但没有逐题结果，所以规模之间不能做配对检验。"
               "留出题（F 节，stats_eval.py）没有只看查询行这个条件。"))
J["checks"]["lines"] = checks

# ---------- markdown ----------
md = []
g1 = lambda r, v: [G1[nm][r][v] for nm in NAMES]
rng_txt = lambda es: f"{100 * min(e['acc'] for e in es):.1f}–{100 * max(e['acc'] for e in es):.1f}%"
d3z = g1("distribute_three", "zero")
pm1 = [G2[nm][t]["zero"] for nm in NAMES for t in ("prog:-1", "prog:+1")]
pm2 = [G2[nm][t]["zero"] for nm in NAMES for t in ("prog:-2", "prog:+2")]
rows2 = {nm: [len([x for x in ROWS[nm] if dof(x) == d]) for d in (-2, 2)] for nm in NAMES}
pmin = min(v["p_exact"] for t in tests.values() for v in t.values())
# the summary states these in words: stop if the data say otherwise
allk = lambda es, full: all((e["k"] == e["n"]) if full else (e["k"] == 0) for e in es)
assert allk(g1("constant", "zero"), True) and allk(g1("copy", "zero"), False) and allk(pm1, True)
assert all(G3[nm]["abs_d"]["1"]["acc"] == 1.0 for nm in NAMES)
n_pm1, n_pm2 = n1_d[-1] + n1_d[1], n1_d[-2] + n1_d[2]
r2lo, r2hi = min(min(v) for v in rows2.values()), max(max(v) for v in rows2.values())
kc = [G4["constant"]["corrupted"][K]["acc"] for K in (1, 2, 4)]
multi = [(nm, t) for nm in NAMES for t in TASKS2 if len(sol2[nm][t]) > 1]
multi_txt = "、".join(f"{nm} 的 {t}" for nm, t in multi) or "没有"
md.append("# G. 只看查询行的基线（zero-shot），和完整、打乱上下文放在一起\n")
md.append("**摘要**\n")
md.append(f"1. 数字都来自原测试集（v1 每个任务 200 题，v2 每个 d / k 120 题，3B 的 K 扫描另抽 200 题），每道题都算，**没有按完整上下文答对筛选**；只存了准确率的那几份，n 按种子重建并核对过。")
pv1 = [tests[nm]["v1"]["p_exact"] for nm in NAMES]
md.append(f"2. 只看查询行：constant 四个规模都是 100%（200/200），copy 都是 0%（0/200）；progression d=±1 都是 100%（每个符号 120/120），"
          f"d=±2 是 {rng_txt(pm2)}（每个符号 5 种查询行里只答对 {r2lo}–{r2hi} 种）；dist3 是 {rng_txt(d3z)}，和 1/7 = 14.3% 分不开"
          f"（精确二项检验 p = {min(pv1):.2f}–{max(pv1):.2f}；3B 另一批 {100 * G4['distribute_three']['zero'][0]['acc']:.1f}%，p = {tests['3B']['K_sweep_K0']['p_exact']:.2f}），1/7 也正是只看查询行能达到的上限。")
md.append(f"3. constant 和 d=±1 的 progression 只看查询行就能答对，这两类题完整上下文的高准确率查询行一行就够了；copy、arithmetic（只看查询行 {rng_txt(g1('arithmetic', 'zero'))}）、d=±2 和 dist3 要靠上下文。")
md.append(f"4. 打乱标签（K=2）把 constant 压到 {rng_txt(g1('constant', 'corrupted'))}、混合 d 的 progression 压到 {rng_txt(g1('progression', 'corrupted'))}，都远低于只看查询行，说明打乱的上下文在主动改答案；"
          f"copy 打乱后 {rng_txt(g1('copy', 'corrupted'))}，和只看查询行一样低；dist3 打乱后还有 {rng_txt(g1('distribute_three', 'corrupted'))}，高于只看查询行，打乱只换第三格，前两列仍然露出整个值集合（G7）。"
          f"3B 的 K=0（只有查询矩阵的两行）打乱后 constant 还有 {100 * G4['constant']['corrupted'][0]['acc']:.1f}%，K=1 / 2 / 4 是 " + " / ".join(f"{100 * x:.1f}%" for x in kc) + "。")
md.append(f"5. v1 混合 d 的 progression 只看查询行是 {rng_txt(g1('progression', 'zero'))}，按 d 推算（G3）：d=±1 的 {n_pm1} 题全对，d=±2 的 {n_pm2} 题对 "
          + " / ".join(f"{100 * G3[nm]['abs_d']['2']['acc']:.1f}%" for nm in NAMES) + "（3B / 7B / 14B / 32B）。\n")

md.append("**说明**\n")
md.append("- 生成：`python -I p7/zero_shot_table.py`（在 `02_rpm_rule_fv` 下运行，只读原始运行的汇总文件，不需要模型）。数值在 `zero_shot_table.json`。")
md.append(f"- 三种提示：完整 = 原样；打乱标签 = 所有上下文行的第三格在行间打乱，直到没有一行符合规则（arithmetic 有 {N1['arithmetic']['full'] - N1['arithmetic']['corrupted']} / {N1['arithmetic']['full']} 题打乱失败，按原脚本不计入）；只看查询行 = `[q0] [q1] [`。答对 = top-1 token 是答案数字。")
md.append("- 来源：v1 `results/<规模>/v1_K2/behavior.csv`（`rule_fv.py`，K=2，种子 0，示例矩阵的 d 是混合的）；v2 `results/<规模>/v2_prog_succ/behavior.csv`（`prog_succ.py`，K=2，种子 1，示例矩阵和查询矩阵同一个 d）；3B 的 K 扫描 `results/behavior/behavior.csv`（`behavior.py`，种子 0，自己的 200 题）。")
md.append("- 这些都是**原测试集**的数（F 节的留出题另算），每道题都计入，**没有按完整上下文答对筛选**（向量那些表是筛过的）。v1、v2 只存了准确率，n 是按种子重建题目得到的，核对见 G7。四个规模用的是同一批题。")
md.append("- 百分数，[ ] 内是 Wilson 95% 区间。只看查询行的提示只由查询行决定，种类很少（constant 9 种，progression 每个 d 5–7 种），区间说的是按生成器抽题时的准确率，适用范围就是这几种提示。\n")

md.append("### G1. 四个规模 × 五个任务（v1，原测试集，K=2）\n")
md.append("| 任务 | 条件 | n | 3B | 7B | 14B | 32B |")
md.append("|---|---|---|---|---|---|---|")
for r in ALL:
    for v in CONDS:
        n_txt = str(N1[r][v]) + (f"（{distinct1[r]} 种查询行，可能 {len(POSSIBLE[r])} 种）" if v == "zero" else "")
        md.append(f"| {SHORT[r]} | {CN[v]} | {n_txt} | " + " | ".join(cell(G1[nm][r][v]) for nm in NAMES) + " |")
md.append("\n参照：constant、progression、arithmetic、copy 的答案由查询行完全决定（照规则算，只看查询行的上限是 100%），copy 和 arithmetic 只看查询行时信息是够的，模型不看上下文就不按这两条规则答；"
          "dist3 的答案是查询行没出现的那个数，只看查询行的机会水平和上限都是 1/7 = 14.3%（G7）。progression 混合了 4 个 d（d = −2 / −1 / +1 / +2 各 "
          + " / ".join(str(n1_d[d]) for d in DS) + " 题），按 d 拆开见 G2（v2 的题）和 G3（v1 这批题，推算）。\n")

md.append("### G2. progression 按 d、+k 按 k（v2，原测试集，每格 120 题，K=2）\n")
md.append("progression 的示例矩阵和查询矩阵用同一个 d（v1 是混合的）。+k 任务是 6 行 `[x] [x+k]` 加 `[q] [`，打乱 = 第二格在行间打乱；只看查询行就是 `[q] [`。"
          f"只看查询行那一行的括号里是答对的查询行种数 / 可能的种数（v2 测试集里每种都出现过；由各查询行的题数凑出答对的题数，有不止一种凑法的：{multi_txt}，用 v1 的合计定下来，见 G3）。\n")
md.append("| 任务 | 条件 | n | 3B | 7B | 14B | 32B |")
md.append("|---|---|---|---|---|---|---|")
for t in TASKS2:
    for v in CONDS:
        cells = []
        for nm in NAMES:
            c_ = cell(G2[nm][t][v])
            if v == "zero":
                if t.startswith("prog"):
                    nr = len([x for x in ROWS[nm] if dof(x) == int(t.split(":")[1])])
                else:
                    sl = sol2[nm][t]
                    nr = len(sl[0]) if len(sl) == 1 else "?"
                c_ += f"（{nr}/{len(poss2[t])}）"
            cells.append(c_)
        md.append(f"| {t} | {CN[v]} | {N2[t][v]} | " + " | ".join(cells) + " |")
md.append("")

md.append("### G3. v1 那批题的只看查询行，按 d 拆开（由 v2 推算）\n")
md.append("只看查询行的提示只由查询行决定，贪心解码是确定的，所以同一种查询行在任何一次运行里要么总对、要么总错。"
          f"v2 里每个 d 的 5–7 种查询行都出现过，由各自的题数凑出答对的题数，就知道每个规模答对哪几种（不止一种凑法的：{multi_txt}，用 v1 的合计选；"
          f"其余规模只有一种凑法，v1 的合计是独立核对：" + "，".join(f"{nm} 推算 {G3[nm]['v1_total']['predicted']}、实测 {G3[nm]['v1_total']['measured']}"
                                                   for nm in NAMES if not G3[nm]["v1_total_used_to_choose"]) + "）。再按 v1 测试集里各查询行的题数加起来。\n")
md.append("| 规模 | d=−2（n=" + str(n1_d[-2]) + "） | d=−1（n=" + str(n1_d[-1]) + "） | d=+1（n=" + str(n1_d[1]) + "） | d=+2（n=" + str(n1_d[2]) +
          "） | d=±2 合并 | 推算合计 / 实测合计 | d=±2 答对的查询行 | 按生成器的期望 |")
md.append("|---|---|---|---|---|---|---|---|---|")
for nm in NAMES:
    e = G3[nm]
    rows_txt = "；".join(f"d={d:+d}：" + ("、".join(f"({x[0]},{x[1]})" for x in e["rows_correct"][f"{d:+d}"]) or "无") for d in (-2, 2))
    md.append(f"| {nm} | " + " | ".join(cell(e["by_d"][f"{d:+d}"]) for d in DS) + f" | {cell(e['abs_d']['2'])} | "
              f"{e['v1_total']['predicted']} / {e['v1_total']['measured']}{'（用来选）' if e['v1_total_used_to_choose'] else ''} | {rows_txt} | {100 * e['generator_expectation']:.0f}% |")
ck = J["G3_v1_prog_zero_by_d_derived"]["check_3B_Ksweep_K0"]
md.append(f"\n“按生成器的期望”：枚举 `gen_item` 每一次能抽到的 (d, 三个起点)，{'没有一种被拒' if PREJ == 0 else f'{PREJ} 种被拒'}，"
          "所以 d 各占四分之一、查询行在这个 d 的 5 或 7 个起点里均匀；这一列是按这个分布算的总体准确率，测试集抽到的是 "
          + " / ".join(f"{100 * G1[nm]['progression']['zero']['acc']:.1f}%" for nm in NAMES) + "。\n")
md.append("3B 的独立核对（没用来推算）：")
md.append(f"- K 扫描 K=0 的 200 道 progression 题（另一批，d = −2 / −1 / +1 / +2 各 "
          + " / ".join(str(sum(c for x, c in cntK.items() if dof(x) == d)) for d in DS) + f" 题）：推算答对 {ck['predicted']} 题，实测 {ck['measured']} 题。")
for lab, e in amb_meas.items():
    md.append(f"- 歧义题只看查询行（K=0，{e['n']} 题），{e['label']}：推算 {e['predicted']} 题，实测 {e['measured']} 题。")
md.append("")

md.append("### G4. 3B：示例矩阵个数 K = 0 / 1 / 2 / 4（`behavior.py`，另抽的 200 题）\n")
md.append("K=0 的“完整”只有查询矩阵的两行上下文；只看查询行和 K 无关，只在 K=0 测了一次。n 小于 200 的格子在括号里写了 n（打乱失败的题不计）。\n")
md.append("| 任务 | 条件 | K=0 | K=1 | K=2 | K=4 |")
md.append("|---|---|---|---|---|---|")
for r in ALL:
    for v in CONDS:
        cs = []
        for K in (0, 1, 2, 4):
            e = G4[r][v].get(K)
            cs.append("—" if e is None else cell(e) + (f"（n={e['n']}）" if e["n"] != 200 else ""))
        md.append(f"| {SHORT[r]} | {CN[v]} | " + " | ".join(cs) + " |")
md.append("")

md.append("### G5. 歧义题：只看查询行时答哪条规则\n")
md.append("（a）3B 实测（`behavior.py`，每种 100 题）：“上下文规则”= 完整上下文该答的，“另一规则”= 查询行也符合的那条。\n")
md.append("| 题型（上下文规则 \\| 另一规则） | 只看查询行：上下文规则 | 只看查询行：另一规则 | 完整 K=0：上下文规则 | 完整 K=0：另一规则 | 完整 K=2：上下文规则 | 完整 K=2：另一规则 |")
md.append("|---|---|---|---|---|---|---|")
for lab, e in G5["measured_3B_K0"].items():
    a_, b_ = lab.split("|")
    md.append(f"| {SHORT[a_]} \\| {SHORT[b_]} | " + " | ".join(cell(e[c][w]) for c in ("zero", "full_K0", "full_K2") for w in ("rule", "alt")) + " |")
md.append("\n（b）规则移植用的 Webb 题（`v2_transplant/items.json`，每个规模 100 题，查询行 (a+d, a+2d)）：只看查询行会答 a+3d 的比例是**推算**的（G3 的答对查询行），"
          f"后面几列是同一批题不注入时实测的跟随率（`transplant_items.csv`，intervention = none）。题目（逐题比对矩阵）：{item_txt}。\n")
md.append("| 规模 | 题数（d = −2 / −1 / +1 / +2） | 只看查询行 → a+3d（推算） | 完整 K=0 → a+3d / → a | 完整 K=2 → a+3d / → a | 打乱上下文 K=2（A 节的“置灰”）→ a+3d / → a |")
md.append("|---|---|---|---|---|---|")
for nm in NAMES:
    e = G5["derived_transplant"][nm]
    mm = e["measured_no_intervention"]
    pair = lambda c: f"{cell(mm[c]['prog'])} / {cell(mm[c]['dist3'])}" if c in mm else "—"
    md.append(f"| {nm} | {e['n']}（" + " / ".join(str(e['d_counts'][f'{d:+d}']) for d in DS) + f"） | {cell(e['query_row_only_a3d'])} | "
              f"{pair('full_K0')} | {pair('full_K2')} | {pair('corrupted')} |")
md.append("")

md.append("### G6. 核对给定的说法\n")
md.append("| 说法 | 实际数字（只看查询行） | 结论 |")
md.append("|---|---|---|")
md.append("| constant 约 100% | " + " / ".join(cell(e) for e in g1("constant", "zero")) + f"（3B / 7B / 14B / 32B，各 200 题，{distinct1['constant']} 种查询行全对）；3B 另一批 {cell(G4['constant']['zero'][0])} | 成立 |")
md.append("| copy 约 0% | " + " / ".join(cell(e) for e in g1("copy", "zero")) + f"（各 200 题，{distinct1['copy']} 种查询行没有一种答对）；3B 另一批 {cell(G4['copy']['zero'][0])} | 成立 |")
md.append(f"| progression d=±1 约 100% | v2：d=−1 和 d=+1 在四个规模上都是 120/120，{cell(G2['3B']['prog:-1']['zero'])}；"
          f"{len(poss2['prog:-1']) + len(poss2['prog:+1'])} 种查询行全对；v1 这批题里 d=±1 的 {n_pm1} 题推算也全对 | 成立 |")
md.append("| progression d=±2 在 0–47% | v2：d=−2 " + " / ".join(f"{100 * G2[nm]['prog:-2']['zero']['acc']:.1f}%" for nm in NAMES)
          + "，d=+2 " + " / ".join(f"{100 * G2[nm]['prog:+2']['zero']['acc']:.1f}%" for nm in NAMES)
          + "（3B / 7B / 14B / 32B，各 120 题）；按查询行算，d=−2 / d=+2 答对 " + "，".join(f"{nm} {rows2[nm][0]}/5、{rows2[nm][1]}/5" for nm in NAMES)
          + f" | 成立（最高 {100 * max(e['acc'] for e in pm2):.1f}%）；更准确的说法是每个符号 5 种查询行里答对 {r2lo}–{r2hi} 种 |")
md.append("| dist3 约 1/7 | " + " / ".join(cell(e) for e in d3z) + "（各 200 题）；精确二项检验对 1/7："
          + "，".join(f"{nm} p = {tests[nm]['v1']['p_exact']:.2f}" for nm in NAMES)
          + f"；3B 另一批 {cell(G4['distribute_three']['zero'][0])}，p = {tests['3B']['K_sweep_K0']['p_exact']:.2f}（3B 两个检验 Holm 后 "
          + " / ".join(f"{v['p_holm']:.2f}" for v in tests["3B"].values()) + "） | 成立：在机会水平，1/7 也是只看查询行的上限 |")
md.append("")
md.append("检验族：只做了“dist3 只看查询行 = 1/7”的精确二项检验，每个模型内部做 Holm（3B 两个：原测试集和 K 扫描那批；其他规模各一个，不需校正）。其余说法是描述性的，看 Wilson 区间。\n")

md.append("### G7. 核对和限制\n")
for a_, b_ in checks:
    md.append(f"- **{a_}**：{b_}")
md.append("")
open(os.path.join(OUT, "zero_shot_table.md"), "w").write("\n".join(md) + "\n")
json.dump(J, open(os.path.join(OUT, "zero_shot_table.json"), "w"), indent=1, ensure_ascii=False, default=float)
print("\n".join(md))
