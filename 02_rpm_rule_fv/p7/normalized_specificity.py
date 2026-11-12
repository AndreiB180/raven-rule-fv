"""Normalized specificity of the rule vectors across scale (p7 / normalized_specificity, 11/09).

Question: is the specificity of the dist3 vector flat across scale once the vector's own effect is factored out?

Data: held-out v1 items of stats_eval.py (results/srvA_1108/Qwen2.5-<size>/stats_eval/items.csv.gz) with the definitions
of stats_analysis.py section F1: corrupted context, k = 10, alpha 1, only items the model solves in full context;
correct = top-1 token is the answer digit; margin = log P(answer) - max log P(other digit) (nats).

Index  I = (own - control) / (own - none), once on accuracy and once on the mean margin.
  control "single": the best single OTHER rule vector, fv:constant / progression / distribute_three / arithmetic minus the
                    own rule (no ctrl:mean_of_rules, no copy), chosen by accuracy on the same items; an accuracy tie goes to
                    the candidate with the higher mean margin (the stronger control).
  control "F1":     F1's control, the best of the other rule vectors and ctrl:mean_of_rules (no copy), chosen by
                    accuracy with stats_analysis.py's rule (a tie goes to the first column).
  I = 1: the control does nothing beyond no injection; I = 0: the control does as much as the own vector; I > 1: the
  control moves the model away from the answer.
Targets: distribute_three at 3B / 7B / 14B / 32B, constant at 3B / 7B / 14B.

Item identity across scales: stats_eval.py's v1 held-out generation (the train / valid exclusions rebuilt from rule_fv.py's
seed 0, then seed 1000) is replayed with rpm_gen, no model, for each scale's own target list (7B has no arithmetic
vector). The replay must reproduce every stored item id, matrix, answer and seen_as_shot flag of every v1 target; the
full and corrupted prompt strings (sha256) are then compared across scales. Items identical -> every cross-scale
comparison is paired on the common items, otherwise it falls back to independent resampling (unpaired).

Statistics as in stats_analysis.py section F: bootstrap over items, 2000 resamples, percentile 95% intervals (one draw
matrix per rule, shared by the rule's scales when their items are identical, so cross-scale differences are paired);
exact sign test for paired accuracy differences, Wilcoxon signed-rank for paired margin differences; Holm within each
family (written to the output: per model, all within-model tests of this file; per rule, all cross-scale tests).
usage: python -I p7/normalized_specificity.py [results dir] [out dir]     (defaults ../results and ../stats/p7)
"""
import hashlib
import json
import os
import random
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.dont_write_bytecode = True                      # importing rpm_gen must not write into the project's __pycache__
sys.path.insert(0, PROJ)
import rpm_gen as G  # noqa: E402

root = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(PROJ, "results")
out = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(PROJ, "stats", "p7")
os.makedirs(out, exist_ok=True)
SRVA = os.path.join(root, "srvA_1108")
SIZES = ["3B", "7B", "14B", "32B"]
TARGETS = {"distribute_three": ["3B", "7B", "14B", "32B"], "constant": ["3B", "7B", "14B"]}
LOG2N = {s: float(np.log2(float(s[:-1]))) for s in SIZES}      # nominal sizes 3 / 7 / 14 / 32 billion
Z = 1.959963984540054
B = 2000
LPS = [f"lp{d}" for d in range(10)]
K_SHOTS = 2
V1_SPLITS = (("train", 200), ("valid", 120), ("test", 200))     # rebuild_v1 in stats_eval.py (seed 0)
rng = np.random.default_rng(0)
key = lambda m: tuple(map(tuple, m))
short = lambda c: c.replace("fv:", "").replace("ctrl:", "").replace("distribute_three", "dist3")
RN = {"distribute_three": "dist3", "constant": "constant"}


# ---------- helpers copied from stats_analysis.py ----------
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


def fmt_p(p):
    return "< 0.001" if p < 1e-3 else f"{p:.3f}"


def load_items(name, sub="stats_eval"):
    f = os.path.join(SRVA, f"Qwen2.5-{name}", sub, "items.csv.gz")
    df = pd.read_csv(f, dtype={"matrix": str})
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


# ---------- statistics on a fixed bootstrap draw matrix ----------
def pct(bs):
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def sign_p(d):
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    return float(stats.binomtest(pos, pos + neg, 0.5).pvalue) if pos + neg else 1.0


def wilcoxon_p(d):
    return float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


def paired(x, y, idx, kind):
    """x - y over the same items: mean, bootstrap 95% CI on the draws idx, exact sign test (acc) or Wilcoxon (lgt)."""
    d = np.asarray(x, float) - np.asarray(y, float)
    return [float(d.mean()), *pct(d[idx].mean(1)), sign_p(d) if kind == "acc" else wilcoxon_p(d)]


def ratio(own, ctrl, none):
    return (own - ctrl) / (own - none)


def slope(ys, xs):
    """OLS slope of ys (list over scales of arrays or floats) on xs."""
    x = np.asarray(xs, float) - np.mean(xs)
    Y = np.stack([np.asarray(y, float) for y in ys], -1)
    return (Y - Y.mean(-1, keepdims=True)) @ x / (x @ x)


# ---------- item identity: replay stats_eval.py's generation without the model ----------
def rebuild_v1(seed=0, n_split=V1_SPLITS):
    """stats_eval.py rebuild_v1: per rule the train / valid query matrices (excluded from the held-out test) and every
    matrix used as a shot; plus the prompts of the first test item (compared with config.json's example)."""
    rg = random.Random(seed)
    ALL = G.RULES + ["copy"]
    new_item = lambda r: G.gen_copy_item(rg) if r == "copy" else G.gen_item(r, rg)
    shot = lambda r: G.gen_copy_item(rg)["matrix"] if r == "copy" else G.gen_matrix(r, rg)
    pool = {r: [shot(r) for _ in range(300)] for r in ALL}
    used, first = {}, {}
    for r in ALL:
        q, s = set(), set()
        for split, m in n_split:
            for i in range(m):
                it = new_item(r)
                shots = rg.sample(pool[r], K_SHOTS)
                pr = [G.build_prompt(it, shots, v, rg) for v in ("full", "corrupted", "zero")]
                if split == "test" and i == 0:
                    first[r] = pr
                if split != "test":
                    q.add(key(it["matrix"]))
                    s.update(key(x) for x in shots)
        used[r] = (q, s)
    return used, first


def replay_heldout(targets, used, seed, n_rule):
    """stats_eval.py's v1 held-out loop without the model: per target the evaluated items with id, matrix, answer,
    seen_as_shot and the sha256 of the full and the corrupted prompt."""
    rg = random.Random(seed)
    res = {}
    for r in targets:
        excl_q, shots_seen = used[r]
        new_item = (lambda: G.gen_copy_item(rg)) if r == "copy" else (lambda r=r: G.gen_item(r, rg))
        shot_m = (lambda: G.gen_copy_item(rg)["matrix"]) if r == "copy" else (lambda r=r: G.gen_matrix(r, rg))
        test, seen = [], set()
        for _ in range(20000):
            if len(test) >= n_rule:
                break
            it = new_item()
            k_ = key(it["matrix"])
            if k_ in excl_q or k_ in seen:
                continue
            seen.add(k_)
            test.append(it)
        rows = []
        for n, it in enumerate(test):
            shots = []
            while len(shots) < K_SHOTS:
                m = shot_m()
                if key(m) != key(it["matrix"]):
                    shots.append(m)
            full, cor = G.build_prompt(it, shots, "full", rg), G.build_prompt(it, shots, "corrupted", rg)
            if cor is None:
                continue
            rows.append({"item": n, "matrix": "|".join("".join(map(str, x)) for x in it["matrix"]), "answer": int(it["answer"]),
                         "seen_as_shot": key(it["matrix"]) in shots_seen,
                         "sha_full": hashlib.sha256(full.encode()).hexdigest(), "sha_cor": hashlib.sha256(cor.encode()).hexdigest()})
        res[r] = pd.DataFrame(rows).set_index("item")
    return res


DF, REP, IDENT = {}, {}, {"per_scale": {}, "per_rule": {}}
used0, first0 = rebuild_v1()
for s in SIZES:
    DF[s] = load_items(s)
    meta = json.load(open(os.path.join(SRVA, f"Qwen2.5-{s}", "stats_eval", "meta.json")))
    cfg = json.load(open(os.path.join(SRVA, f"Qwen2.5-{s}", "v1_K2", "config.json")))
    a = cfg["args"]
    same_cfg = (a["seed"], a["K"], a["n_train"], a["n_valid"], a["n_test"]) == (0, K_SHOTS, 200, 120, 200)
    ex = cfg["example"]
    first_ok = all(first0[t] == [ex[t]["full"], ex[t]["corrupted"], ex[t]["zero"]] for t in first0)
    targets = [m["target"] for m in meta["items"] if m["task"] == "v1"]
    REP[s] = replay_heldout(targets, used0, meta["args"]["seed"], meta["args"]["n_rule"])
    st = DF[s][(DF[s].task == "v1") & (DF[s].cond == "none")].set_index("item")
    match = {}
    for t in targets:
        x, y = REP[s][t], st[st.target == t]
        match[t] = bool(x.index.equals(y.index) and (x.matrix == y.matrix).all() and (x.answer == y.answer.astype(int)).all()
                        and (x.seen_as_shot == y.seen_as_shot.astype(bool)).all())
    IDENT["per_scale"][s] = {"v1_targets_in_order": targets, "heldout_seed": meta["args"]["seed"], "n_rule": meta["args"]["n_rule"],
                             "v1_config_as_rebuilt": bool(same_cfg), "first_test_item_matches_config": bool(first_ok),
                             "replay_matches_stored": match}
    if not (same_cfg and first_ok and all(match.values())):
        print(f"WARNING {s}: the replay does not reproduce the stored items: {IDENT['per_scale'][s]}")

# ---------- per rule: item sets, identity, draws ----------
TAB, DRAW = {}, {}
for r, scales in TARGETS.items():
    for s in scales:
        TAB[(r, s)] = item_table(DF[s], "v1", r, 1.0)
    sets = {s: set(TAB[(r, s)][0].index) for s in scales}
    common = sorted(set.intersection(*sets.values()))
    replay_ok = all(IDENT["per_scale"][s]["replay_matches_stored"].get(r, False) for s in scales)
    same = []
    for i in common:
        rows = [DF[s][(DF[s].task == "v1") & (DF[s].target == r) & (DF[s].cond == "none") & (DF[s].item == i)].iloc[0] for s in scales]
        reps = [REP[s][r].loc[i] for s in scales] if replay_ok else []
        same.append(len({(x.matrix, int(x.answer)) for x in rows}) == 1
                    and replay_ok and len({(x.sha_full, x.sha_cor) for x in reps}) == 1)
    common = [i for i, ok in zip(common, same) if ok]
    identical = replay_ok and all(sets[s] == set(common) for s in scales)
    paired_ok = len(common) >= 20
    hashes = {s: hashlib.sha256("".join(REP[s][r].loc[i].sha_full + REP[s][r].loc[i].sha_cor for i in sorted(sets[s])).encode()).hexdigest()[:16]
              for s in scales} if replay_ok else {}
    IDENT["per_rule"][r] = {"scales": scales, "n_full_correct": {s: len(sets[s]) for s in scales}, "n_common_identical": len(common),
                            "all_items_identical": bool(identical), "cross_scale": "paired" if paired_ok else "unpaired",
                            "prompt_set_sha256_16": hashes}
    nU = len(common)
    idxU = rng.integers(0, nU, (B, nU)) if paired_ok else None
    own_draw = {}
    for s in scales:
        n = len(sets[s])
        own_draw[s] = idxU if (identical and paired_ok) else rng.integers(0, n, (B, n))
    DRAW[r] = {"common": common, "idxU": idxU, "own": own_draw, "identical": identical, "paired": paired_ok}


# ---------- per scale ----------
def candidates(C, r):
    own = f"fv:{r}"
    single = [f"fv:{x}" for x in G.RULES if x != r and f"fv:{x}" in C.columns]
    f1 = [c for c in C.columns if (c.startswith("fv:") and c not in (own, "fv:copy")) or c == "ctrl:mean_of_rules"]
    return single, f1


def choose(C, M, r):
    single, f1 = candidates(C, r)
    c1 = max(single, key=lambda c: (C[c].mean(), M[c].mean()))
    cF = max(f1, key=lambda c: C[c].mean())
    return c1, cF


def boot_means(X, cols, idx):
    return {c: X[c].to_numpy()[idx].mean(1) for c in cols}


def index_block(C, M, own, none, ctrl, idx):
    """index on accuracy and margin with a fixed control: point, bootstrap CI, and its pieces."""
    cols = [own, none, ctrl]
    CB, MB = boot_means(C, cols, idx), boot_means(M, cols, idx)
    res = {}
    for kind, X, XB in (("acc", C, CB), ("lgt", M, MB)):
        pt = ratio(X[own].mean(), X[ctrl].mean(), X[none].mean())
        bs = ratio(XB[own], XB[ctrl], XB[none])
        res[kind] = [float(pt), *pct(bs)]
        res[kind + "_denominator_le0_share"] = float(np.mean(XB[own] - XB[none] <= 0))
    return res, CB, MB


def reselect_index(C, M, r, own, none, idx, rule):
    """index with the control re-chosen inside every resample (by accuracy; single: ties -> higher margin)."""
    single, f1 = candidates(C, r)
    cands = single if rule == "single" else f1
    A = np.stack([C[c].to_numpy()[idx].mean(1) for c in cands], 1)
    Mm = np.stack([M[c].to_numpy()[idx].mean(1) for c in cands], 1)
    if rule == "single":
        j = np.where(A == A.max(1, keepdims=True), Mm, -np.inf).argmax(1)
    else:
        j = A.argmax(1)
    rows = np.arange(len(idx))
    o_a, n_a = C[own].to_numpy()[idx].mean(1), C[none].to_numpy()[idx].mean(1)
    o_m, n_m = M[own].to_numpy()[idx].mean(1), M[none].to_numpy()[idx].mean(1)
    share = {cands[k]: float(np.mean(j == k)) for k in range(len(cands)) if np.any(j == k)}
    return {"acc": list(pct(ratio(o_a, A[rows, j], n_a))), "lgt": list(pct(ratio(o_m, Mm[rows, j], n_m))), "chosen_share": share}


PER, BOOT = {r: {} for r in TARGETS}, {r: {} for r in TARGETS}
F1J = None
f1_path = os.path.join(PROJ, "stats", "stats.json")
if os.path.exists(f1_path):
    F1J = json.load(open(f1_path)).get("heldout")
for r, scales in TARGETS.items():
    for s in scales:
        C, M, S = TAB[(r, s)]
        idx = DRAW[r]["own"][s]
        own, none = f"fv:{r}", "none"
        single, f1 = candidates(C, r)
        c1, cF = choose(C, M, r)
        n = len(C)
        e = {"n": n, "n_seen_as_shot": int(S.sum()), "control_single": c1, "control_F1": cF,
             "candidates": {c: {"acc": float(C[c].mean()), "margin": float(M[c].mean()), "in_single": c in single}
                            for c in f1},
             "acc": {c: list(wilson(int(C[c].sum()), n)) for c in dict.fromkeys([none, own, c1, cF])},
             "margin_mean": {c: float(M[c].mean()) for c in dict.fromkeys([none, own, c1, cF])},
             "ties_single": [c for c in single if c != c1 and C[c].mean() == C[c1].mean()],
             "ties_F1": [c for c in f1 if c != cF and C[c].mean() == C[cF].mean()]}
        e["own_minus_none"] = {"acc": paired(C[own], C[none], idx, "acc"), "lgt": paired(M[own], M[none], idx, "lgt")}
        e["own_minus_single"] = {"acc": paired(C[own], C[c1], idx, "acc"), "lgt": paired(M[own], M[c1], idx, "lgt")}
        e["own_minus_F1"] = {"acc": paired(C[own], C[cF], idx, "acc"), "lgt": paired(M[own], M[cF], idx, "lgt")}
        e["index"], e["control_minus_none"] = {}, {}
        BOOT[r][s] = {}
        for lab, ctrl in (("single", c1), ("F1", cF)):
            blk, CB, MB = index_block(C, M, own, none, ctrl, idx)
            e["index"][lab] = blk
            BOOT[r][s][lab] = {"acc": ratio(CB[own], CB[ctrl], CB[none]), "lgt": ratio(MB[own], MB[ctrl], MB[none])}
            # what the control itself does (= (1 - I) x (own - none)); interval only, not tested
            e["control_minus_none"][lab] = {"acc": paired(C[ctrl], C[none], idx, "acc")[:3], "lgt": paired(M[ctrl], M[none], idx, "lgt")[:3]}
        BOOT[r][s]["own_minus_none"] = {"acc": boot_means(C, [own], idx)[own] - boot_means(C, [none], idx)[none],
                                        "lgt": boot_means(M, [own], idx)[own] - boot_means(M, [none], idx)[none]}
        # sensitivity 1: control re-chosen inside each resample
        e["index_reselected"] = {lab: reselect_index(C, M, r, own, none, idx, lab) for lab in ("single", "F1")}
        # sensitivity 2: logit index with the control chosen by mean margin instead of accuracy
        m1, mF = max(single, key=lambda c: M[c].mean()), max(f1, key=lambda c: M[c].mean())
        e["index_lgt_margin_chosen"] = {}
        for lab, ctrl in (("single", m1), ("F1", mF)):
            blk, _, _ = index_block(C, M, own, none, ctrl, idx)
            e["index_lgt_margin_chosen"][lab] = {"control": ctrl, "lgt": blk["lgt"]}
        # sensitivity 3: items never used as a shot in an extraction prompt (same controls)
        keep = ~S.reindex(C.index).to_numpy()
        Cs, Ms = C[keep], M[keep]
        rs = np.random.default_rng(7)
        idx_s = rs.integers(0, len(Cs), (B, len(Cs)))       # same draws at every scale (same items)
        e["strict"] = {"n": int(keep.sum())}
        for lab, ctrl in (("single", c1), ("F1", cF)):
            blk, _, _ = index_block(Cs, Ms, own, none, ctrl, idx_s)
            e["strict"][lab] = {"acc": blk["acc"], "lgt": blk["lgt"]}
        # consistency with stats_analysis.py F1 (stats/stats.json)
        if F1J is not None and s in F1J and r in F1J[s]["v1"]:
            f = F1J[s]["v1"][r]
            e["check_vs_F1"] = {"same_control": f["best_other"] == cF, "same_n": f["n"] == n,
                                "acc_diff_point_abs_err": abs(f["acc_vs_best"][0] - e["own_minus_F1"]["acc"][0]),
                                "lgt_diff_point_abs_err": abs(f["lgt_vs_best"][0] - e["own_minus_F1"]["lgt"][0]),
                                "acc_p_raw_abs_err": abs(f["acc_vs_best"][3] - e["own_minus_F1"]["acc"][3]),
                                "lgt_p_raw_abs_err": abs(f["lgt_vs_best"][3] - e["own_minus_F1"]["lgt"][3])}
        PER[r][s] = e

# Holm within model: every within-model test of this file (own - none, own - single, own - F1 control; acc and logit;
# every rule analysed at that scale; a control that is the same vector under both definitions is tested once)
FAM_W = {}
for s in SIZES:
    tests = []
    for r, scales in TARGETS.items():
        if s not in scales:
            continue
        e = PER[r][s]
        cons = ["own_minus_none", "own_minus_single"] + (["own_minus_F1"] if e["control_F1"] != e["control_single"] else [])
        tests += [(r, c, k) for c in cons for k in ("acc", "lgt")]
    adj = holm([PER[r][s][c][k][3] for r, c, k in tests])
    for (r, c, k), q in zip(tests, adj):
        PER[r][s][c][k + "_holm"] = float(q)
    for r, scales in TARGETS.items():
        if s in scales and PER[r][s]["control_F1"] == PER[r][s]["control_single"]:
            for k in ("acc", "lgt"):
                PER[r][s]["own_minus_F1"][k + "_holm"] = PER[r][s]["own_minus_single"][k + "_holm"]
    FAM_W[s] = [f"{RN[r]}: {c} ({k})" for r, c, k in tests]

# ---------- cross scale ----------
CROSS, TREND, FAM_X = {}, {}, {}
for r, scales in TARGETS.items():
    D = DRAW[r]
    res = {"mode": "paired" if D["paired"] else "unpaired", "n_common": len(D["common"]), "pairs": {}}
    if D["paired"]:
        U, idx = D["common"], D["idxU"]
        pieces = {}
        for s in scales:
            C, M, _ = TAB[(r, s)]
            C, M = C.loc[U], M.loc[U]
            own = f"fv:{r}"
            e = PER[r][s]
            pieces[s] = {}
            for lab, ctrl in (("single", e["control_single"]), ("F1", e["control_F1"]), ("none", "none")):
                pieces[s][lab] = {"acc": (C[own] - C[ctrl]).to_numpy(), "lgt": (M[own] - M[ctrl]).to_numpy()}
            # indices on the common items with the common draws (identical to the per-scale ones when all items are common)
            for lab, ctrl in (("single", e["control_single"]), ("F1", e["control_F1"]),
                              ("singleM", e["index_lgt_margin_chosen"]["single"]["control"])):
                for kind, X in (("acc", C), ("lgt", M)):
                    pieces[s][f"I_{lab}_{kind}"] = ratio(X[own].to_numpy()[idx].mean(1), X[ctrl].to_numpy()[idx].mean(1),
                                                         X["none"].to_numpy()[idx].mean(1))
                    pieces[s][f"I_{lab}_{kind}_pt"] = ratio(X[own].mean(), X[ctrl].mean(), X["none"].mean())
        tests = []
        for s1, s2 in combinations(scales, 2):
            pr = {}
            for lab in ("single", "F1", "none"):
                for kind in ("acc", "lgt"):
                    pr[f"own_minus_{lab}_{kind}"] = paired(pieces[s2][lab][kind], pieces[s1][lab][kind], idx, kind)
                    tests.append((f"{s1}-{s2}", f"own_minus_{lab}_{kind}"))
            for lab in ("single", "F1"):
                for kind in ("acc", "lgt"):
                    pt = pieces[s2][f"I_{lab}_{kind}_pt"] - pieces[s1][f"I_{lab}_{kind}_pt"]
                    pr[f"index_{lab}_{kind}"] = [float(pt), *pct(pieces[s2][f"I_{lab}_{kind}"] - pieces[s1][f"I_{lab}_{kind}"])]
            res["pairs"][f"{s1}-{s2}"] = pr
        adj = holm([res["pairs"][p][t][3] for p, t in tests])
        for (p, t), q in zip(tests, adj):
            res["pairs"][p][t].append(float(q))                     # [mean, lo, hi, p, p_holm]
        FAM_X[r] = [f"{p}: {t}" for p, t in tests]
        # descriptive trend: OLS slope per doubling of the nominal parameter count, paired bootstrap
        xs = [LOG2N[s] for s in scales]
        tr = {}
        for lab, kinds in (("single", ("acc", "lgt")), ("F1", ("acc", "lgt")), ("singleM", ("lgt",))):
            for kind in kinds:
                tr[f"index_{lab}_{kind}"] = [float(slope([pieces[s][f"I_{lab}_{kind}_pt"] for s in scales], xs)),
                                             *pct(slope([pieces[s][f"I_{lab}_{kind}"] for s in scales], xs))]
        for kind in ("acc", "lgt"):
            pts = [pieces[s]["none"][kind].mean() for s in scales]
            bss = [pieces[s]["none"][kind][idx].mean(1) for s in scales]
            tr[f"own_minus_none_{kind}"] = [float(slope(pts, xs)), *pct(slope(bss, xs))]
            for lab in ("single", "F1"):
                pts = [pieces[s][lab][kind].mean() for s in scales]
                bss = [pieces[s][lab][kind][idx].mean(1) for s in scales]
                tr[f"own_minus_{lab}_{kind}"] = [float(slope(pts, xs)), *pct(slope(bss, xs))]
        TREND[r] = tr
    else:
        # no common items: compare the per-scale bootstrap distributions as independent samples (CIs only, no tests)
        for s1, s2 in combinations(scales, 2):
            pr = {}
            for lab in ("single", "F1"):
                for kind in ("acc", "lgt"):
                    pt = PER[r][s2]["index"][lab][kind][0] - PER[r][s1]["index"][lab][kind][0]
                    pr[f"index_{lab}_{kind}"] = [float(pt), *pct(BOOT[r][s2][lab][kind] - BOOT[r][s1][lab][kind])]
            res["pairs"][f"{s1}-{s2}"] = pr
        FAM_X[r] = []
    CROSS[r] = res


# ---------- verdict ----------
def direction(ci):
    return "rising" if ci[1] > 0 else "falling" if ci[2] < 0 else "flat"


VERDICT = {r: {k: direction(v) for k, v in TREND[r].items()} for r in TREND}

# ---------- markdown ----------
md = []
P = lambda x: f"{100 * x:.0f}%"
pp = lambda t: f"{100 * t[0]:+.0f} [{100 * t[1]:+.0f}, {100 * t[2]:+.0f}]"
nn = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
ii = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
d3, ct = PER["distribute_three"], PER["constant"]
td, tc = TREND.get("distribute_three", {}), TREND.get("constant", {})
xd = CROSS["distribute_three"]["pairs"]


def rng_txt(vals, f="{:.2f}"):
    return f"{f.format(min(vals))}–{f.format(max(vals))}"


md.append("# 归一化特异性：dist3 / constant 规则向量随规模的变化（p7）\n")
# Chinese summary: numbers and direction words come from the results (direction = sign of the slope's 95% interval)
S3, SC = TARGETS["distribute_three"], TARGETS["constant"]
j3 = lambda f: " / ".join(f(s) for s in S3)
ci_s = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
VZ = {"rising": "上升", "falling": "下降", "flat": "持平"}
v3 = VERDICT["distribute_three"]
c1s = sorted({d3[s]["control_single"] for s in S3})
cfs = [s for s in S3 if d3[s]["control_F1"] == "ctrl:mean_of_rules"]
low2 = sorted(S3, key=lambda s: d3[s]["index"]["F1"]["lgt"][0])[:2]
low2 = [s for s in S3 if s in low2]
sg = np.sign(np.diff([d3[s]["index"]["F1"]["lgt"][0] for s in S3]))
alt_F1 = bool(len(sg) > 1 and np.all(sg != 0) and np.all(sg[1:] != sg[:-1]))      # up-down-up or down-up-down


def sig_pairs(r, name):
    """pairwise index differences whose paired 95% interval excludes 0, and the one scale they all share (if any)."""
    ps = [(p, v[name]) for p, v in CROSS[r]["pairs"].items() if v[name][1] > 0 or v[name][2] < 0]
    if not ps:
        return ps, None
    common_ = set.intersection(*(set(p.split("-")) for p, _ in ps))
    return ps, (common_.pop() if len(common_) == 1 else None)


if "falling" not in (v3["index_single_acc"], v3["index_single_lgt"]):
    lead = "没有随规模下降"
elif v3["index_single_acc"] == v3["index_single_lgt"] == "falling":
    lead = "随规模下降"
else:
    lead = "在准确率和 logit 上随规模的方向不一致"
sp_l, sp_s = sig_pairs("distribute_three", "index_single_lgt")
bump = ""
if sp_s is not None:
    vals = {s: d3[s]["index"]["single"]["lgt"][0] for s in S3}
    hi_lo = "偏高" if vals[sp_s] == max(vals.values()) else "偏低" if vals[sp_s] == min(vals.values()) else "不同"
    bump = f"成对比较里 logit 指数区间不含 0 的差都和 {sp_s} 有关（{sp_s} {hi_lo}，见 4a）；"
summary = [
    f"- 一句话结论：按向量自己的效果（自己 − 不注入）归一化以后，dist3 的特异性{lead}，logit 指数{VZ[v3['index_single_lgt']]}、准确率指数{VZ[v3['index_single_acc']]}"
    f"（对照取单一其他规则向量里最好的，{'四个规模都是 ' + short(c1s[0]) if len(c1s) == 1 else '各规模不同'}）。",
    f"- 指数 (自己 − 对照) / (自己 − 不注入)，3B / 7B / 14B / 32B：logit {j3(lambda s: format(d3[s]['index']['single']['lgt'][0], '.2f'))}，"
    f"每翻一倍参数 {ci_s(td['index_single_lgt'])}；准确率 {j3(lambda s: format(d3[s]['index']['single']['acc'][0], '.2f'))}，每翻一倍 {ci_s(td['index_single_acc'])}。{bump}"
    f"没归一化的特异性（自己 − {short(c1s[0]) if len(c1s) == 1 else '单一对照'}，logit）从 {d3[S3[0]]['own_minus_single']['lgt'][0]:+.2f} 降到 {d3[S3[-1]]['own_minus_single']['lgt'][0]:+.2f} nats，"
    f"向量自己的效果（自己 − 不注入，logit）是 {j3(lambda s: format(d3[s]['own_minus_none']['lgt'][0], '+.2f'))} nats（每翻一倍 {ci_s(td['own_minus_none_lgt'])}）"
    + ("，两者按差不多的比例一起变小。" if v3["index_single_lgt"] == "flat" else "。"),
    f"- 换成 F1 的对照（{'、'.join(cfs)} 选中 ctrl:mean_of_rules）：准确率 {j3(lambda s: format(d3[s]['index']['F1']['acc'][0], '.2f'))}，"
    f"logit {j3(lambda s: format(d3[s]['index']['F1']['lgt'][0], '.2f'))}（logit 每翻一倍 {ci_s(td['index_F1_lgt'])}，按斜率算{VZ[v3['index_F1_lgt']]}"
    f"{'，但高低交替' if alt_F1 else ''}，{'、'.join(low2)} 最低）。"
    f"mean_of_rules 是各规则向量的平均，里面有 dist3 向量本身（7B 没有 arithmetic 向量，占 1/3；其他规模占 1/4），注入在 dist3 自己的层。",
    f"- constant（{SC[0]}–{SC[-1]}）：单一对照的指数，准确率 {' / '.join(format(ct[s]['index']['single']['acc'][0], '.2f') for s in SC)}，"
    f"其他规则的向量里最好的，在 constant 题上的准确率也只有 {100 * min(ct[s]['acc'][ct[s]['control_single']][0] for s in SC):.1f}–{100 * max(ct[s]['acc'][ct[s]['control_single']][0] for s in SC):.1f}%；"
    f"它自己的效果（logit {' / '.join(format(ct[s]['own_minus_none']['lgt'][0], '+.2f') for s in SC)} nats，每翻一倍 {ci_s(tc['own_minus_none_lgt'])}）"
    + ("比 dist3 下降得更快。" if tc["own_minus_none_lgt"][2] < td["own_minus_none_lgt"][1] else "也随规模变化。"),
    f"- 留出题在各规模上是同一批（dist3 {IDENT['per_rule']['distribute_three']['n_common_identical']} 题、constant {IDENT['per_rule']['constant']['n_common_identical']} 题；"
    "题号、矩阵、答案、完整和打乱提示都相同，按种子重放核对过），跨规模比较都逐题配对。"
    if all(IDENT["per_rule"][r]["all_items_identical"] for r in TARGETS)
    else "- 留出题在各规模之间不完全相同，跨规模比较见正文“题目是否相同”一条。",
]
md += summary
md.append("")
md.append("## 数据和定义\n")
idd, idc = IDENT["per_rule"]["distribute_three"], IDENT["per_rule"]["constant"]
md.append(f"- 留出题：`stats_eval.py` 的 v1 部分，打乱上下文，k=10，α=1，只用完整上下文答对的题（F1 的筛法）。"
          f"dist3 每个规模 n = {' / '.join(str(idd['n_full_correct'][s]) for s in idd['scales'])}，constant n = {' / '.join(str(idc['n_full_correct'][s]) for s in idc['scales'])}。"
          "准确率 = top-1 是答案数字；logit = 答案数字的 log 概率减去其余 9 个数字里最大的（nats）。")
md.append("- 指数 I = (自己 − 对照) / (自己 − 不注入)，准确率和 logit 各算一次。I = 1：对照比不注入没有多做什么；I = 0：对照和自己的向量一样好；I > 1：对照把答案推得比不注入还远。")
md.append("- 单一对照：其他规则的向量（fv:constant / progression / distribute_three / arithmetic，去掉自己的规则，不含 mean_of_rules 和 copy）里准确率最高的，在同一批题上挑；"
          "准确率并列时取 logit 均值高的（对照更强的一边）。F1 对照：`stats_analysis.py` F1 的“其他最高”，候选里多了 ctrl:mean_of_rules，规则相同（并列取列序第一个）。"
          "两种对照都在每个规模自己的题上挑。")
md.append("- 两种对照的差别：每个 fv:<规则> 注入在那条规则自己选出的层；ctrl:mean_of_rules 是全部已提取规则向量的平均（含被测规则自己的向量），注入在被测规则的层（`rule_fv.py` 的 layer_of，`stats_eval.py` 相同）。"
          "7B 没有 arithmetic 向量（valid 完整上下文准确率 0.28，低于提取门槛 0.3，见 7B 的 `v1_K2/log.txt`），所以 7B 的单一对照候选少一个，mean_of_rules 是 3 个向量的平均。32B 的头按 AtP 选，其他规模按精确 CIE 选。")
ok_all = all(all(v["replay_matches_stored"].values()) and v["first_test_item_matches_config"] for v in IDENT["per_scale"].values())
md.append(f"- 题目是否相同：按 `stats_eval.py` 的种子（v1 train / valid 用 0 重建排除集，留出题用 1000）用 `rpm_gen` 重放出题过程，不用模型。"
          f"重放结果和四个规模存下的每条 v1 规则的题号、矩阵、答案、seen_as_shot 逐题{'全部一致' if ok_all else '有不一致（见 json）'}。"
          f"constant 和 dist3 的完整提示和打乱提示（sha256）在四个规模上逐题相同（dist3 {idd['n_common_identical']} 题，constant {idc['n_common_identical']} 题）。"
          "出题只依赖每个规模的规则列表；constant、progression、dist3 排在 arithmetic 前面，所以 7B 少了 arithmetic 也不影响这三条规则的题（7B 的 copy 题因此和其他规模不同，本节不用）。"
          "跨规模的比较因此都是逐题配对的。")
md.append(f"- 统计：区间是对题目 bootstrap {B} 次的百分位区间；同一条规则的几个规模用同一组重抽样下标（题目相同），所以跨规模的差是配对的。"
          "准确率差用逐题差值的精确符号检验，logit 差用 Wilcoxon 符号秩检验。Holm 校正分两类族："
          "（1）每个模型内部，本文件这个模型的全部检验（自己 − 不注入、自己 − 单一对照、自己 − F1 对照 × 准确率 / logit × 规则；两种对照是同一个向量时只算一次）："
          + "，".join(f"{s} {len(FAM_W[s])} 个" for s in SIZES) + "；"
          "（2）每条规则的全部跨规模检验（规模对 × 三种差 × 两个指标）：" + "，".join(f"{RN[r]} {len(FAM_X[r])} 个" for r in FAM_X) + "。"
          "指数本身和指数的差只给 bootstrap 区间，不做检验。")
md.append("")

md.append("## 1. 每个规模：准确率、logit 均值和选中的对照\n")
md.append("| 规模 | 规则 | n | 不注入 | 自己的向量 | 单一对照（是哪个） | F1 对照（是哪个） | logit 均值：不注入 / 自己 / 单一 / F1 |")
md.append("|---|---|---|---|---|---|---|---|")
for r, scales in TARGETS.items():
    for s in scales:
        e = PER[r][s]
        a_, m_ = e["acc"], e["margin_mean"]
        own, c1, cF = f"fv:{r}", e["control_single"], e["control_F1"]
        tie = f"；并列：{', '.join(short(c) for c in e['ties_single'])}" if e["ties_single"] else ""
        md.append(f"| {s} | {RN[r]} | {e['n']} | {P(a_['none'][0])} [{P(a_['none'][1])}, {P(a_['none'][2])}] | {P(a_[own][0])} [{P(a_[own][1])}, {P(a_[own][2])}] | "
                  f"{P(a_[c1][0])} [{P(a_[c1][1])}, {P(a_[c1][2])}]（{short(c1)}{tie}） | {P(a_[cF][0])} [{P(a_[cF][1])}, {P(a_[cF][2])}]（{short(cF)}） | "
                  f"{m_['none']:+.2f} / {m_[own]:+.2f} / {m_[c1]:+.2f} / {m_[cF]:+.2f} |")
md.append("")
md.append("候选向量的准确率（logit 均值），F1 的候选全部列出，单一对照只在 fv:* 里挑：\n")
md.append("| 规模 | 规则 | " + " | ".join(["constant", "progression", "dist3", "arithmetic", "mean_of_rules"]) + " |")
md.append("|---|---|---|---|---|---|---|")
for r, scales in TARGETS.items():
    for s in scales:
        cd = PER[r][s]["candidates"]
        cells = []
        for c in ("fv:constant", "fv:progression", "fv:distribute_three", "fv:arithmetic", "ctrl:mean_of_rules"):
            cells.append("自己" if c == f"fv:{r}" else (f"{P(cd[c]['acc'])}（{cd[c]['margin']:+.2f}）" if c in cd else "无"))
        md.append(f"| {s} | {RN[r]} | " + " | ".join(cells) + " |")
md.append("")

md.append("## 2. 每个规模：自己 − 不注入，自己 − 对照（逐题配对）\n")
chk = [PER[r][s].get("check_vs_F1") for r, sc in TARGETS.items() for s in sc]
f1_same = all(c is not None and c["same_control"] and c["same_n"] and max(c["acc_diff_point_abs_err"], c["lgt_diff_point_abs_err"],
                                                                          c["acc_p_raw_abs_err"], c["lgt_p_raw_abs_err"]) < 1e-9 for c in chk)
md.append("准确率差是百分点，logit 差是 nats，[ ] 是 95% bootstrap 区间，p 是本文件“每个模型内部”族的 Holm 校正后 p。"
          + ("“自己 − F1 对照”的对照、n、点估计和未校正 p 都和 `stats.json` 里 F1 的数完全相同（脚本逐格核对），区间来自本脚本的重抽样，和 F1 表差在小数点后的随机误差。\n"
             if f1_same else "“自己 − F1 对照”和 `stats.json` 里 F1 的数没有逐格对上，见 json 的 check_vs_F1。\n"))
md.append("| 规模 | 规则 | 自己 − 不注入：准确率 | p | logit 差 | p | 自己 − 单一对照：准确率 | p | logit 差 | p | 自己 − F1 对照：准确率 | p | logit 差 | p |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r, scales in TARGETS.items():
    for s in scales:
        e = PER[r][s]
        cells = []
        for c in ("own_minus_none", "own_minus_single", "own_minus_F1"):
            cells += [pp(e[c]["acc"]), fmt_p(e[c]["acc_holm"]), nn(e[c]["lgt"]), fmt_p(e[c]["lgt_holm"])]
        md.append(f"| {s} | {RN[r]} | " + " | ".join(cells) + " |")
md.append("")

md.append("## 3. 归一化指数 I = (自己 − 对照) / (自己 − 不注入)\n")
md.append("“对照 − 不注入”是对照向量自己带来的变化（= (1 − I) × (自己 − 不注入)），只给区间，不做检验。\n")
md.append("| 规模 | 规则 | 单一对照：I 准确率 | I logit | 对照 − 不注入：准确率 | logit | F1 对照：I 准确率 | I logit | 对照 − 不注入：准确率 | logit |")
md.append("|---|---|---|---|---|---|---|---|---|---|")
for r, scales in TARGETS.items():
    for s in scales:
        ix, cn = PER[r][s]["index"], PER[r][s]["control_minus_none"]
        md.append(f"| {s} | {RN[r]} | {ii(ix['single']['acc'])} | {ii(ix['single']['lgt'])} | {pp(cn['single']['acc'])} | {nn(cn['single']['lgt'])} | "
                  f"{ii(ix['F1']['acc'])} | {ii(ix['F1']['lgt'])} | {pp(cn['F1']['acc'])} | {nn(cn['F1']['lgt'])} |")
md.append("")
bad_den = max(PER[r][s]["index"][lab][k + "_denominator_le0_share"] for r, sc in TARGETS.items() for s in sc for lab in ("single", "F1") for k in ("acc", "lgt"))
md.append(f"所有重抽样里分母（自己 − 不注入）≤ 0 的比例最大是 {bad_den:.3f}，比值的区间没有被接近 0 的分母拉宽。")
for r, scales in TARGETS.items():
    for s in scales:
        e = PER[r][s]
        if e["index"]["single"]["lgt"][0] > 1.05:
            c1, mc = e["control_single"], e["index_lgt_margin_chosen"]["single"]
            md.append(f"{s} {RN[r]} 的单一对照 logit 指数 {e['index']['single']['lgt'][0]:.2f} 大于 1：选中的 {short(c1)}（准确率 {100 * e['acc'][c1][0]:.1f}%"
                      f"{'，和 ' + '、'.join(short(c) for c in e['ties_single']) + ' 并列，按 logit 取了较高的' if e['ties_single'] else ''}）"
                      f"把 logit 压到不注入以下（{e['margin_mean'][c1]:+.2f} 对 {e['margin_mean']['none']:+.2f}）；改用 logit 最高的候选（{short(mc['control'])}）是 {mc['lgt'][0]:.2f}（第 5 节）。")
md.append("")

md.append("## 4. 跨规模（同一批题，逐题配对）\n")
md.append("### 4a. 指数的差（大规模 − 小规模），配对 bootstrap 区间\n")
md.append("| 规则 | 规模对 | 单一对照：准确率 | 单一对照：logit | F1 对照：准确率 | F1 对照：logit |")
md.append("|---|---|---|---|---|---|")
for r, scales in TARGETS.items():
    for pr, v in CROSS[r]["pairs"].items():
        md.append(f"| {RN[r]} | {pr.replace('-', ' → ')} | {nn(v['index_single_acc'])} | {nn(v['index_single_lgt'])} | {nn(v['index_F1_acc'])} | {nn(v['index_F1_lgt'])} |")
md.append("")
LABS = {"index_single_acc": "单一对照、准确率", "index_single_lgt": "单一对照、logit", "index_F1_acc": "F1 对照、准确率", "index_F1_lgt": "F1 对照、logit"}
for r in TARGETS:
    parts = []
    for nm, lab in LABS.items():
        ps, _ = sig_pairs(r, nm)
        parts.append(f"{lab}：" + ("、".join(f"{p.replace('-', '→')}（{'+' if v[0] > 0 else '−'}）" for p, v in ps) if ps else "无"))
    md.append(f"{RN[r]} 区间不含 0 的指数差（括号里是方向）：" + "；".join(parts) + "。")
md.append("")
md.append("### 4b. 逐题 (自己 − 对照) 的差（大规模 − 小规模），没有归一化\n")
md.append("每道题先算这个规模的 自己 − 对照（准确率 0/±1，logit nats），再取两个规模的逐题差。p 是这条规则跨规模族的 Holm 校正后 p（准确率：精确符号检验；logit：Wilcoxon）。"
          "最后两组是 自己 − 不注入（向量自己的效果）。\n")
md.append("| 规则 | 规模对 | 单一：准确率 | p | 单一：logit | p | F1：准确率 | p | F1：logit | p | 自己 − 不注入：准确率 | p | logit | p |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r, scales in TARGETS.items():
    if CROSS[r]["mode"] != "paired":
        continue
    for pr, v in CROSS[r]["pairs"].items():
        cells = []
        for lab in ("single", "F1", "none"):
            a_, l_ = v[f"own_minus_{lab}_acc"], v[f"own_minus_{lab}_lgt"]
            cells += [pp(a_), fmt_p(a_[4]), nn(l_), fmt_p(l_[4])]
        md.append(f"| {RN[r]} | {pr.replace('-', ' → ')} | " + " | ".join(cells) + " |")
md.append("")
md.append("### 4c. 趋势：每翻一倍参数（按名义规模 3 / 7 / 14 / 32 B 取 log2）的最小二乘斜率，配对 bootstrap 区间\n")
md.append("只有 3–4 个规模，斜率只用来描述方向，不当作涌现的检验。\n")
md.append("| 规则 | 指数（单一，准确率） | 指数（单一，logit） | 指数（单一，logit，按 logit 选对照） | 指数（F1，准确率） | 指数（F1，logit） | 自己 − 不注入：准确率（百分点） | 自己 − 不注入：logit | 自己 − 单一：logit | 自己 − F1：logit |")
md.append("|---|---|---|---|---|---|---|---|---|---|")
for r in TREND:
    t = TREND[r]
    md.append(f"| {RN[r]} | {nn(t['index_single_acc'])} | {nn(t['index_single_lgt'])} | {nn(t['index_singleM_lgt'])} | {nn(t['index_F1_acc'])} | {nn(t['index_F1_lgt'])} | "
              f"{pp(t['own_minus_none_acc'])} | {nn(t['own_minus_none_lgt'])} | {nn(t['own_minus_single_lgt'])} | {nn(t['own_minus_F1_lgt'])} |")
md.append("")
md.append("方向按斜率区间判断（区间在 0 以上为上升，在 0 以下为下降，含 0 为持平）：" + "；".join(
    f"{RN[r]} " + "，".join(f"{LABS.get(k, k)} {VZ[v]}" for k, v in VERDICT[r].items() if k in LABS) for r in VERDICT) + "。\n")

md.append("## 5. 稳健性\n")
md.append("### 5a. 每次重抽样里重新挑对照（把“挑最好的”这一步的随机性算进区间）\n")
md.append("| 规模 | 规则 | 单一：I 准确率 | I logit | 重抽样里选中的单一对照 | F1：I 准确率 | I logit | 重抽样里选中的 F1 对照 |")
md.append("|---|---|---|---|---|---|---|---|")
ci2 = lambda t: f"[{t[0]:.2f}, {t[1]:.2f}]"
shr = lambda d: "，".join(f"{short(c)} {100 * v:.0f}%" for c, v in sorted(d.items(), key=lambda kv: -kv[1]))
for r, scales in TARGETS.items():
    for s in scales:
        rs_ = PER[r][s]["index_reselected"]
        md.append(f"| {s} | {RN[r]} | {ci2(rs_['single']['acc'])} | {ci2(rs_['single']['lgt'])} | {shr(rs_['single']['chosen_share'])} | "
                  f"{ci2(rs_['F1']['acc'])} | {ci2(rs_['F1']['lgt'])} | {shr(rs_['F1']['chosen_share'])} |")
md.append("")
md.append("### 5b. logit 指数改用 logit 均值最高的候选做对照；去掉在提取提示里当过示例矩阵的题（对照沿用全部题上选的那个）\n")
md.append("| 规模 | 规则 | 按 logit 选：单一 I logit（是哪个） | F1 I logit（是哪个） | 严格子集 n | 单一：I 准确率 | I logit | F1：I 准确率 | I logit |")
md.append("|---|---|---|---|---|---|---|---|---|")
for r, scales in TARGETS.items():
    for s in scales:
        mc, st_ = PER[r][s]["index_lgt_margin_chosen"], PER[r][s]["strict"]
        md.append(f"| {s} | {RN[r]} | {ii(mc['single']['lgt'])}（{short(mc['single']['control'])}） | {ii(mc['F1']['lgt'])}（{short(mc['F1']['control'])}） | "
                  f"{st_['n']} | {ii(st_['single']['acc'])} | {ii(st_['single']['lgt'])} | {ii(st_['F1']['acc'])} | {ii(st_['F1']['lgt'])} |")
md.append("")

# ---------- json ----------
J = {"meta": {"question": "Is dist3 specificity flat across scale once the vector's own effect is factored out?",
              "index": "(own - control) / (own - none), on accuracy and on mean logit margin (nats)",
              "items": "held-out v1 items of stats_eval.py, corrupted context, k=10, alpha 1, solved in full context (F1)",
              "controls": {"single": "best single other rule vector fv:{constant,progression,distribute_three,arithmetic} minus own; "
                                     "by accuracy on the same items, ties -> higher mean margin",
                           "F1": "stats_analysis.py F1: best of other fv:* (no copy) and ctrl:mean_of_rules, by accuracy, ties -> first column"},
              "bootstrap": {"B": B, "rng": "numpy default_rng(0) for the main draws; default_rng(7) for the strict subset",
                            "interval": "percentile 2.5 / 97.5", "paired_across_scales": {r: DRAW[r]["paired"] for r in TARGETS}},
              "tests": "exact sign test (accuracy), Wilcoxon signed-rank (logit), as stats_analysis.py",
              "holm_families": {"within_model": FAM_W, "cross_scale_per_rule": FAM_X},
              "trend": "OLS slope on log2(nominal size in billions: 3, 7, 14, 32), per doubling; descriptive",
              "lists": "[point, lo, hi] or [point, lo, hi, p_raw] or [point, lo, hi, p_raw, p_holm]; within-model p_holm in *_holm keys"},
     "summary_zh": summary, "item_identity": IDENT, "per_scale": PER, "cross_scale": CROSS, "trend": TREND,
     "verdict_from_trend_ci": VERDICT}
json.dump(J, open(os.path.join(out, "normalized_specificity.json"), "w"), indent=1, ensure_ascii=False, default=float)
open(os.path.join(out, "normalized_specificity.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
