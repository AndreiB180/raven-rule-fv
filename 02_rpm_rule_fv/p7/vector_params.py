"""Per-vector parameter table for the appendix (p7, 2026-11-09).

For every model x vector: CIE type, k, injection layer l and l/L, vector norm, number of prompts behind the head means,
the CIE ranking and the layer choice, valid accuracy at the best and second-best layer, and flags for near-ties
(best - second-best <= 1 item) and for layer choices that differ between runs (v1 / headsel vs k_sweep).

Only stored results are read (no model, no GPU, nothing is modified):
  results/srvA_1108/Qwen2.5-<size>/v1_K2/        config.json, summary.json, behavior.csv, layer_sweep.csv, cie_<rule>.csv
  results/srvA_1108/Qwen2.5-<size>/v2_prog_succ/ config.json, heads.json, layer_sweep.csv, log.txt (n_mean / n_cie lines)
  results/srvA_1108/Qwen2.5-<size>/stats_eval/items.csv.gz        layer and alpha actually used in the held-out evaluation
  results/srvA_1108/Qwen2.5-32B/stats_eval_headsel/               meta.json (AtP / exact head selection, k = 10, 80), items
  results/srvA_1108/Qwen2.5-32B/exact_cie_constant/               exact_vs_atp.csv, cie_constant_exact.csv, k_sweep/k_sweep.csv
  results/{,Qwen2.5-<size>/}{v1_K2,v2_prog_succ}                original srv0 runs, checked equal to the srvA re-run
  results/{,Qwen2.5-<size>/}k_sweep/k_sweep.csv                 same vectors, layer re-chosen on 60 fresh valid prompts
  results/srvA_1108/Qwen2.5-<size>/prog_resplit/meta.json         context only (re-extracted progression vectors)
The original train / valid / test prompts are rebuilt with rpm_gen.py and the seeds of rule_fv.py (0) / prog_succ.py (1),
without the model, only to count items whose corrupted prompt could not be built; the rebuild is checked against the
first test item saved in every config.json.

Sample sizes (rule_fv.py, prog_succ.py):
  head means   first min(n_mean, #solved) train items solved in full context (rule_fv: of 200 train items, n_mean 100, count
               not logged -> n_mean_status; prog_succ: of 120 train items, n_mean 100, logged)
  CIE          first min(n_cie, n_sel) of the layer-selection prompts (rule_fv: n_cie 50; prog_succ: n_cie 40, logged)
  layer        valid items solved in full context whose corrupted prompt exists (rule_fv: of 120; prog_succ: of 80 per
               task, pooled = union of the four). n_sel is read off layer_sweep.csv: every stored accuracy is count / n_sel;
               the smallest common denominator, bounded by the full-context valid count (behavior.csv) and the number of
               rebuilt valid items with a corrupted prompt, leaves exactly one candidate (asserted).
Statistics: proportions with Wilson 95% intervals (as stats_analysis.py). Best and second-best layer are paired on the same
valid prompts, but only per-layer accuracies are stored, so no test is run; p_sign_min = 2^(1 - delta) is the smallest
two-sided exact sign-test p that a gap of delta items could reach (all discordant items in one direction). No Holm family.
The v1 head-mean count is inferred from a beta-binomial predictive of the train full-context solve count (train items are
drawn from the same generator as valid / test): 100 when P(#solved <= 99) < 1e-6, otherwise reported as not saved.
usage: <python> -I p7/vector_params.py      -> stats/p7/vector_params.md, stats/p7/vector_params.json
"""
import json
import os
import random
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EXP)
sys.dont_write_bytecode = True    # read-only with respect to the experiment folder (no __pycache__ writes)
import rpm_gen as G  # noqa: E402  generator and rule checks only

RES = os.path.join(EXP, "results")
OUT = os.path.join(EXP, "stats", "p7")
SIZES = ["3B", "7B", "14B", "32B"]
OLD = {"3B": RES, "7B": os.path.join(RES, "Qwen2.5-7B"), "14B": os.path.join(RES, "Qwen2.5-14B"),
       "32B": os.path.join(RES, "Qwen2.5-32B")}
SRVA = {m: os.path.join(RES, "srvA_1108", f"Qwen2.5-{m}") for m in SIZES}
V1_RULES = G.RULES + ["copy"]                     # constant, progression, distribute_three, arithmetic, copy
V1_SHORT = {"constant": "constant", "progression": "progression", "distribute_three": "dist3", "arithmetic": "arithmetic",
            "copy": "copy"}
DS = ["-2", "-1", "+1", "+2"]
V2_MAIN = ["prog:+1", "prog:-1", "prog:+2", "prog:-2", "prog:pooled", "plus:+1", "plus:-1", "plus:+2", "plus:-2"]
V2_EXTRA = ["prog:+1@pooledheads", "prog:-1@pooledheads", "prog:+2@pooledheads", "prog:-2@pooledheads", "plus:pooled"]
HEADSEL = ["fvk:constant:atp10", "fvk:constant:exact10", "fvk:constant:atp80", "fvk:constant:exact80"]
KS_N_VALID = 60                                   # k_sweep.py default --n_valid
Z = 1.959963984540054
CHECKS, FAILS, NCOUNT = [], [], [0]


def check(ok, what):
    CHECKS.append({"ok": bool(ok), "check": what})
    if not ok:
        FAILS.append(what)
        print("CHECK FAILED:", what, flush=True)
    return ok


def wilson(k, n):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    den = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / den
    h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def acc_obj(k, n, layer=None):
    p, lo, hi = wilson(k, n)
    d = {"k": int(k), "n": int(n), "p": p, "lo": lo, "hi": hi}
    return {"layer": int(layer), **d} if layer is not None else d


def count_of(v, n, what):
    """Stored accuracy -> integer count; every stored value must be an exact multiple of 1/n."""
    c = v * n
    r = int(round(c))
    NCOUNT[0] += 1
    if abs(c - r) >= 1e-7:
        check(False, f"{what}: {v} * {n} is not an integer count")
    return r


def min_den(vals, nmax=1000):
    for n in range(1, nmax + 1):
        if all(abs(v * n - round(v * n)) < 1e-7 for v in vals):
            return n
    return None


def pin_n(vals, lb, ub, what):
    """Selection-set size: a multiple of the smallest common denominator of the stored accuracies, within [lb, ub]."""
    n0 = min_den(vals)
    cands = [c for c in range(n0, ub + 1, n0) if c >= lb] if n0 else []
    check(len(cands) == 1, f"{what}: unique selection-set size (min denominator {n0}, bounds [{lb}, {ub}], candidates {cands})")
    return (cands[0] if cands else None), n0


def topk_from_csv(path, k):
    c = pd.read_csv(path).sort_values("cie_mean", ascending=False, kind="stable")
    return [[int(a), int(b)] for a, b in zip(c.layer.head(k), c["head"].head(k))]


def jload(p):
    with open(p) as f:
        return json.load(f)


# ---------------- rebuild the original prompts (no model) ----------------
def rebuild_v1(seed=0, K=2, splits=(("train", 200), ("valid", 120), ("test", 200))):
    """rule_fv.py's data: pool of 300 shots per task, then train / valid / test of each task in ALL order."""
    rng = random.Random(seed)
    new_item = lambda r: G.gen_copy_item(rng) if r == "copy" else G.gen_item(r, rng)
    shot = lambda r: G.gen_copy_item(rng)["matrix"] if r == "copy" else G.gen_matrix(r, rng)
    pool = {r: [shot(r) for _ in range(300)] for r in V1_RULES}
    data = {}
    for r in V1_RULES:
        data[r] = {}
        for s, n in splits:
            items = []
            for _ in range(n):
                it = dict(new_item(r))
                shots = rng.sample(pool[r], K)
                for v in ("full", "corrupted", "zero"):
                    it[v] = G.build_prompt(it, shots, v, rng)
                items.append(it)
            data[r][s] = items
    return data


def rebuild_v2(seed=1, K=2, n_tr=120, n_va=80, n_te=120, n_rows=6):
    """prog_succ.py's data: prog:d tasks (d = -2, -1, 1, 2), then plus:k tasks, each train / valid / test."""
    rng = random.Random(seed)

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
        shots = [prog_matrix(d) for _ in range(K)]
        it = dict(it, d=d)
        for v in ("full", "corrupted", "zero"):
            it[v] = G.build_prompt(it, shots, v, rng)
        return it

    def plus_item(k):
        xs = [x for x in range(G.LO, G.HI + 1) if G.ok(x + k)]
        pick = rng.sample(xs, n_rows + 1)
        rows, q = [[x, x + k] for x in pick[:-1]], pick[-1]
        full = "\n".join(G.fmt_row(r) for r in rows) + f"\n[{q}] ["
        cor = None
        for _ in range(1000):
            labs = [r[1] for r in rows]
            rng.shuffle(labs)
            if all(x + k != y for (x, _), y in zip(rows, labs)):
                cor = "\n".join(G.fmt_row([x, y]) for (x, _), y in zip(rows, labs)) + f"\n[{q}] ["
                break
        return {"k": k, "full": full, "corrupted": cor, "zero": f"[{q}] [", "answer": q + k}

    def split(make):
        return {"train": [make() for _ in range(n_tr)], "valid": [make() for _ in range(n_va)],
                "test": [make() for _ in range(n_te)]}

    tasks = {}
    for d in (-2, -1, 1, 2):
        tasks[f"prog:{d:+d}"] = split(lambda d=d: prog_prompts(prog_item(d), d))
    for k in (-2, -1, 1, 2):
        tasks[f"plus:{k:+d}"] = split(lambda k=k: plus_item(k))
    return tasks


D1, D2 = rebuild_v1(), rebuild_v2()
for m in SIZES:
    for run, data in (("v1_K2", D1), ("v2_prog_succ", D2)):
        for root in (SRVA[m], OLD[m]):
            ex = jload(os.path.join(root, run, "config.json"))["example"]
            same = all(all(data[t]["test"][0][v] == ex[t][v] for v in ("full", "corrupted", "zero")) and
                       data[t]["test"][0]["answer"] == ex[t]["answer"] for t in ex)
            check(same and set(ex) == set(data), f"{os.path.relpath(root, RES)}/{run}: rebuilt prompts match config.json examples")
MISSING = {"v1": {r: {s: sum(i["corrupted"] is None for i in its) for s, its in D1[r].items()} for r in V1_RULES},
           "v2": {t: {s: sum(i["corrupted"] is None for i in its) for s, its in D2[t].items()} for t in D2}}


def sweep(g, n, chosen, what):
    """Per-layer valid counts of one vector: best (first argmax, as the extraction scripts), second best, gap."""
    g = g.sort_values("layer")
    cnt = np.array([count_of(v, n, what) for v in g.valid_acc])
    base = {count_of(v, n, what + " base") for v in g.base}
    check(len(base) == 1, f"{what}: one no-injection count per sweep")
    b = int(np.argmax(cnt))
    check(b == chosen, f"{what}: stored layer {chosen} is the first argmax of the valid sweep ({b})")
    oth = [l for l in range(len(cnt)) if l != b]
    c2 = int(cnt[oth].max())
    l2 = [l for l in oth if cnt[l] == c2]
    delta = int(cnt[b]) - c2
    return {"none": acc_obj(base.pop(), n), "best": acc_obj(int(cnt[b]), n, b),
            "second": {**acc_obj(c2, n), "layers": l2}, "delta_items": delta,
            "p_sign_min": 1.0 if delta <= 1 else 2.0 ** (1 - delta),
            "layer_gap_to_second": int(min(abs(l - b) for l in l2)),
            "n_layers_sharing_best": int((cnt == cnt[b]).sum()),
            "layers_within_1_item": [l for l in range(len(cnt)) if cnt[l] >= cnt[b] - 1],
            "counts_by_layer": [int(x) for x in cnt]}


# ---------------- per model ----------------
rows, cross, ctx_resplit, models = [], [], [], {}
for m in SIZES:
    yv1, yv2, ov1, ov2 = (os.path.join(SRVA[m], "v1_K2"), os.path.join(SRVA[m], "v2_prog_succ"),
                          os.path.join(OLD[m], "v1_K2"), os.path.join(OLD[m], "v2_prog_succ"))
    cfg1, cfg1o = jload(f"{yv1}/config.json")["args"], jload(f"{ov1}/config.json")["args"]
    cfg2, cfg2o = jload(f"{yv2}/config.json")["args"], jload(f"{ov2}/config.json")["args"]
    S1, S1o = jload(f"{yv1}/summary.json"), jload(f"{ov1}/summary.json")
    H2, H2o = jload(f"{yv2}/heads.json"), jload(f"{ov2}/heads.json")
    cc = pd.read_csv(f"{yv1}/cie_constant.csv")
    L, H = int(cc.layer.max()) + 1, int(cc["head"].max()) + 1
    # agreement between the srv0 run and the srvA re-run (paths and the later-added --cie flag excepted)
    skip = {"model", "out", "antonym_fv", "antonym_cie", "v1", "cie"}
    check(all(cfg1[a] == cfg1o[a] for a in cfg1o if a not in skip), f"{m} v1 config args equal srv0 vs srvA")
    check(all(cfg2[a] == cfg2o[a] for a in cfg2o if a not in skip), f"{m} v2 config args equal srv0 vs srvA")
    cie1, cie2 = cfg1.get("cie", "exact"), cfg2.get("cie", "exact")   # rule_fv / prog_succ default: exact (fvlib.cie)
    check(cfg1o.get("cie", "exact") == cie1 and cfg2o.get("cie", "exact") == cie2, f"{m} CIE type equal srv0 vs srvA")
    check(S1["best_layer"] == S1o["best_layer"] and S1["heads"] == S1o["heads"] and S1["extracted"] == S1o["extracted"]
          and S1["fv_norm"] == S1o["fv_norm"], f"{m} v1 layers / heads (with order) / norms identical srv0 vs srvA")
    check(H2["best_layer"] == H2o["best_layer"] and H2["norm"] == H2o["norm"]
          and all(H2["heads"][t] == H2o["heads"][t] for t in H2o["heads"] if not t.startswith(("v1:", "antonym"))),
          f"{m} v2 layers / heads / norms identical srv0 vs srvA")
    for run, keys in (("v1_K2", ["rule", "k", "layer"]), ("v2_prog_succ", ["vector", "layer"])):
        a = pd.read_csv(os.path.join(SRVA[m], run, "layer_sweep.csv"))
        b = pd.read_csv(os.path.join(OLD[m], run, "layer_sweep.csv"))
        mm = a.merge(b, on=keys, suffixes=("_y", "_o"))
        check(len(mm) == len(a) == len(b) and (mm.valid_acc_y == mm.valid_acc_o).all() and (mm.base_y == mm.base_o).all(),
              f"{m} {run}/layer_sweep.csv identical srv0 vs srvA ({len(a)} rows)")
    beh = pd.read_csv(f"{yv1}/behavior.csv").set_index("rule")
    ls1 = pd.read_csv(f"{yv1}/layer_sweep.csv")
    ls2 = pd.read_csv(f"{yv2}/layer_sweep.csv")
    check(all(len(g) == L for _, g in ls1.groupby(["rule", "k"])) and all(len(g) == L for _, g in ls2.groupby("vector")),
          f"{m}: every layer sweep covers the {L} layers")
    items = pd.read_csv(f"{SRVA[m]}/stats_eval/items.csv.gz", usecols=["task", "cond", "alpha", "layer"])
    used = {(t, c): (sorted(int(x) for x in set(g.layer)), sorted(float(x) for x in set(g.alpha)))
            for (t, c), g in items.groupby(["task", "cond"])}
    ks_path = os.path.join(OLD[m], "k_sweep", "k_sweep.csv")
    KS = pd.read_csv(ks_path)
    kd = min_den(list(KS.valid_best))
    check(kd is not None and KS_N_VALID % kd == 0, f"{m} k_sweep valid_best values are multiples of 1/{KS_N_VALID} (min den {kd})")
    models[m] = {"L": L, "H": H, "cie_v1": cie1, "cie_v2": cie2, "k_sweep_valid_min_denominator": kd}

    # ---- v1 ----
    for r in V1_RULES:
        okf_valid = count_of(beh.loc[r, "valid_full"], 120, f"{m} {r} valid_full")
        okf_test = count_of(beh.loc[r, "full"], 200, f"{m} {r} test full")
        row = {"model": m, "family": "v1", "vector": r, "source": os.path.relpath(yv1, EXP), "L": L,
               "valid_full_context": acc_obj(okf_valid, 120), "test_full_context": acc_obj(okf_test, 200),
               "rebuilt_missing_corrupted": MISSING["v1"][r]}
        if r not in S1["extracted"]:
            row.update({"extracted": False, "reason": f"valid full-context accuracy {okf_valid}/120 = {okf_valid / 120:.3f} "
                                                      f"< min_acc {cfg1['min_acc']}; rule_fv.py skips extraction"})
            check(okf_valid / 120 < cfg1["min_acc"], f"{m} {r}: skipped because valid full-context acc < min_acc")
            rows.append(row)
            continue
        k = cfg1["k_main"]
        heads = S1["heads"][r]
        layer = S1["best_layer"][r]
        g = ls1[(ls1.rule == r) & (ls1.k == k)]
        cn = MISSING["v1"][r]["valid"]
        n_sel, nmin = pin_n(list(g.valid_acc) + list(g.base), okf_valid - cn, min(okf_valid, 120 - cn), f"{m} v1 {r}")
        sw = sweep(g, n_sel, layer, f"{m} v1 {r} k={k}")
        s_ = okf_valid + okf_test
        bb = stats.betabinom(200, s_ + 1, 320 - s_ + 1)
        p_le99 = float(bb.cdf(99))
        n_mean, status = (cfg1["n_mean"], "inferred") if p_le99 < 1e-6 else (None, "not_saved")
        row.update({
            "extracted": True, "cie": cie1, "k": k, "layer": layer, "l_over_L": layer / L, "norm": S1["fv_norm"][r],
            "heads": heads, "n_mean": n_mean, "n_mean_status": status,
            "n_mean_predictive": {"P_train_solved_le_99": p_le99, "P_train_solved_ge_100": float(bb.sf(99)),
                                  "median": float(bb.median()), "q025": float(bb.ppf(0.025)), "q975": float(bb.ppf(0.975)),
                                  "basis": f"beta-binomial (uniform prior), {s_}/320 valid + test items solved in full context"},
            "n_cie": min(cfg1["n_cie"], n_sel), "n_sel": n_sel, "n_sel_min_denominator": nmin,
            "selection_set": "rule_fv.py valid split (120 items): solved in full context and corrupted prompt exists",
            "cie_prompts": f"first {min(cfg1['n_cie'], n_sel)} of the selection prompts", "valid_selection": sw})
        check(len(heads) == k, f"{m} v1 {r}: {k} heads")
        top = topk_from_csv(f"{yv1}/cie_{r}.csv", k)
        check(sorted(map(tuple, top)) == sorted(map(tuple, heads)), f"{m} v1 {r}: summary heads = top-{k} of cie_{r}.csv")
        row["heads_order_matches_csv"] = top == heads
        u = used.get(("v1", f"fv:{r}"))
        check(u is not None and u[0] == [layer], f"{m} v1 {r}: held-out items use layer {layer} ({u})")
        row["heldout"] = {"layers": u[0], "alphas": u[1]} if u else None
        ks = KS[(KS.rule == r) & (KS.k == k)]
        if len(ks):
            kr = ks.iloc[0]
            check(abs(kr.fv_norm - row["norm"]) < 1e-3, f"{m} {r}: k_sweep k={k} norm equals the v1 vector norm")
            kl = int(kr.layer)
            row["k_sweep"] = {"k": k, "layer": kl, "valid_best": acc_obj(count_of(kr.valid_best, KS_N_VALID, f"{m} ks {r}"), KS_N_VALID),
                              "norm": float(kr.fv_norm), "v1_valid_at_this_layer": acc_obj(sw["counts_by_layer"][kl], n_sel),
                              "source": os.path.relpath(ks_path, EXP)}
            cross.append({"model": m, "vector": f"v1 {V1_SHORT[r]}", "k": k, "cie": cie1, "chosen_layer": layer,
                          "chosen_on": f"rule_fv valid, n={n_sel}", "chosen_valid": sw["best"],
                          "other_run": "k_sweep (60 fresh valid, seed 7)", "other_layer": kl, "other_valid": row["k_sweep"]["valid_best"],
                          "chosen_set_acc_at_other_layer": row["k_sweep"]["v1_valid_at_this_layer"], "abs_layer_diff": abs(kl - layer)})
        rows.append(row)

    # ---- v2 ----
    with open(f"{yv2}/log.txt") as f:
        logged = {t: (int(a), int(b)) for t, a, b in re.findall(r"cie (\S+): n_mean=(\d+) n_cie=(\d+)", f.read())}
    check(set(logged) == {f"prog:{d}" for d in DS} | {f"plus:{d}" for d in DS}, f"{m} v2 log has n_mean / n_cie for the 8 tasks")
    n_task = {}
    for t in [f"prog:{d}" for d in DS] + [f"plus:{d}" for d in DS]:
        g = ls2[ls2.vector == t]
        n_task[t], _ = pin_n(list(g.valid_acc) + list(g.base), 1, cfg2["n_valid"] - MISSING["v2"][t]["valid"], f"{m} v2 {t}")
    for t in V2_MAIN + V2_EXTRA:
        k = cfg2["k_main"]
        base_t, fam = t.split("@")[0], t.split(":")[0]
        pooled = t.endswith("pooled")
        if pooled:
            srcs = [f"{fam}:{d}" for d in DS]
            n_sel = sum(n_task[s] for s in srcs)
            n_mean, n_cie = sum(logged[s][0] for s in srcs), sum(logged[s][1] for s in srcs)
            d_mean, d_cie = "equal-weight mean of the four per-d means (4 x 100)", "four per-d CIE sets concatenated (4 x 40)"
            heads = H2["heads"][t]
        elif "@pooledheads" in t:
            srcs = [base_t]
            n_sel = n_task[base_t]
            n_mean, n_cie = logged[base_t][0], sum(logged[f"prog:{d}"][1] for d in DS)
            d_mean, d_cie = f"means of {base_t}", "heads of prog:pooled (four per-d CIE sets, 4 x 40)"
            heads = H2["heads"]["prog:pooled"]
        else:
            srcs = [t]
            n_sel = n_task[t]
            n_mean, n_cie = logged[t]
            d_mean, d_cie = "logged", "logged; first n_cie of the selection prompts"
            heads = H2["heads"][t]
        g = ls2[ls2.vector == t]
        md0 = min_den(list(g.valid_acc) + list(g.base))
        check(md0 is not None and n_sel % md0 == 0, f"{m} v2 {t}: sweep values are multiples of 1/{n_sel}")
        layer = H2["best_layer"][t]
        sw = sweep(g, n_sel, layer, f"{m} v2 {t}")
        check(len(heads) == k, f"{m} v2 {t}: {k} heads")
        u = used.get(("v2", t))
        check(u is not None and u[0] == [layer], f"{m} v2 {t}: held-out items use layer {layer} ({u})")
        rows.append({"model": m, "family": "v2", "vector": t, "extra": t in V2_EXTRA, "source": os.path.relpath(yv2, EXP),
                     "L": L, "extracted": True, "cie": cie2, "k": k, "layer": layer, "l_over_L": layer / L,
                     "norm": H2["norm"][t], "heads": heads, "n_mean": n_mean,
                     "n_mean_status": "logged (sum of four)" if pooled else "logged", "n_mean_detail": d_mean,
                     "n_cie": n_cie, "n_cie_detail": d_cie, "n_sel": n_sel,
                     "selection_set": ("valid items of the four tasks (80 each)" if pooled else f"valid items of {base_t} (80)")
                     + " solved in full context, corrupted prompt exists",
                     "rebuilt_missing_corrupted_valid": sum(MISSING["v2"][s]["valid"] for s in srcs),
                     "valid_selection": sw, "heldout": {"layers": u[0], "alphas": u[1]} if u else None})

    # ---- context: re-extracted progression vectors on a disjoint split (prog_resplit.py); other heads and means ----
    pr = os.path.join(SRVA[m], "prog_resplit", "meta.json")
    if os.path.exists(pr):
        mp = jload(pr)
        ctx_resplit.append({"model": m, "cie": mp["args"].get("cie"), "layers": mp["best_layer"], "norms": mp["norm"],
                            "source": os.path.relpath(pr, EXP)})

# ---------------- 32B constant: heads ranked by exact CIE vs AtP (stats_eval.py --headsel_state) ----------------
m = "32B"
L = models[m]["L"]
hs_dir = os.path.join(SRVA[m], "stats_eval_headsel")
ex_dir = os.path.join(SRVA[m], "exact_cie_constant")
meta_h = jload(os.path.join(hs_dir, "meta.json"))
eva = pd.read_csv(os.path.join(ex_dir, "exact_vs_atp.csv")).iloc[0]
ks_ex_path, ks_at_path = os.path.join(ex_dir, "k_sweep", "k_sweep.csv"), os.path.join(OLD[m], "k_sweep", "k_sweep.csv")
ks_ex = pd.read_csv(ks_ex_path).set_index("k")
ks_at = pd.read_csv(ks_at_path)
ks_at = ks_at[ks_at.rule == "constant"].set_index("k")
v1c = next(r for r in rows if r["model"] == m and r["family"] == "v1" and r["vector"] == "constant")
check(int(eva.n_cie) == v1c["n_cie"], f"32B constant: exact CIE ran on {int(eva.n_cie)} prompts = v1 n_cie {v1c['n_cie']}")
items_h = pd.read_csv(os.path.join(hs_dir, "items.csv.gz"), usecols=["cond", "alpha", "layer"])
used_h = {c: (sorted(int(x) for x in set(g.layer)), sorted(float(x) for x in set(g.alpha))) for c, g in items_h.groupby("cond")}
kd = min_den(list(ks_ex.valid_best))
check(kd is not None and KS_N_VALID % kd == 0, f"32B exact k_sweep valid_best values are multiples of 1/{KS_N_VALID} (min den {kd})")
hs = {h["name"]: h for h in meta_h["headsel"]}
for name in HEADSEL:
    h = hs[name]
    src = "exact" if "exact" in name else "atp"
    k, n = int(h["k"]), int(h["valid_n"])
    check(n == v1c["n_sel"], f"{name}: selection prompts ({n}) = v1 constant selection set ({v1c['n_sel']})")
    check(count_of(h["valid_none"], n, name) == v1c["valid_selection"]["none"]["k"], f"{name}: no-injection count = v1 constant sweep")
    top = topk_from_csv(os.path.join(ex_dir, "cie_constant_exact.csv") if src == "exact" else
                        os.path.join(SRVA[m], "v1_K2", "cie_constant.csv"), k)
    check(sorted(map(tuple, top)) == sorted(map(tuple, h["heads"])), f"{name}: meta heads = top-{k} of the {src} CIE csv")
    ksr = (ks_ex if src == "exact" else ks_at).loc[k]
    norm = float(ksr.fv_norm)       # k_sweep builds the same vector: same head means, same CIE map, same top-k
    if name == "fvk:constant:atp10":
        check(abs(norm - v1c["norm"]) < 1e-3 and h["layer"] == v1c["layer"] and h["heads"] == v1c["heads"],
              "fvk:constant:atp10 = v1 32B constant vector (norm, layer, heads)")
    u = used_h.get(name)
    check(u is not None and u[0] == [h["layer"]], f"{name}: held-out items use layer {h['layer']} ({u})")
    atp_heads = {tuple(x) for x in hs[f"fvk:constant:atp{k}"]["heads"]}
    ksp = ks_ex_path if src == "exact" else ks_at_path
    row = {"model": m, "family": "headsel", "vector": name, "extra": name == "fvk:constant:atp80", "L": L,
           "source": os.path.relpath(hs_dir, EXP), "extracted": True, "cie": src, "k": k, "layer": int(h["layer"]),
           "l_over_L": h["layer"] / L, "norm": norm, "norm_source": f"{os.path.relpath(ksp, EXP)} (fv_norm, rule constant, k={k})",
           "heads": h["heads"], "overlap_with_atp_topk": len(atp_heads & {tuple(x) for x in h["heads"]}),
           "n_mean": v1c["n_mean"], "n_mean_status": v1c["n_mean_status"] + " (head means of the v1 32B constant vector)",
           "n_cie": int(eva.n_cie) if src == "exact" else v1c["n_cie"],
           "n_cie_detail": "exact per-head CIE on the 50 prompts AtP used (exact_vs_atp.csv)" if src == "exact" else "AtP map of v1",
           "n_sel": n, "selection_set": "rule_fv.py constant valid prompts (same set as the v1 constant vector)",
           "valid_selection": {"none": acc_obj(count_of(h["valid_none"], n, name), n),
                               "best": acc_obj(count_of(h["valid_best"], n, name), n, int(h["layer"])),
                               "second": None, "delta_items": None,
                               "second_reason": "not stored: stats_eval.py --headsel_state keeps only the chosen layer and its "
                                                "valid accuracy (meta.json 'headsel'); no per-layer sweep was saved"},
           "heldout": {"layers": u[0], "alphas": u[1]} if u else None,
           "k_sweep": {"k": k, "layer": int(ksr.layer), "valid_best": acc_obj(count_of(ksr.valid_best, KS_N_VALID, name), KS_N_VALID),
                       "source": os.path.relpath(ksp, EXP)}}
    if name == "fvk:constant:atp10":       # the v1 vector itself: its full sweep exists
        row["valid_selection"] = v1c["valid_selection"]
        row["k_sweep"]["v1_valid_at_this_layer"] = v1c["k_sweep"]["v1_valid_at_this_layer"]
    else:
        cross.append({"model": m, "vector": f"constant {'exact' if src == 'exact' else 'AtP'} k={k}", "k": k, "cie": src,
                      "chosen_layer": int(h["layer"]), "chosen_on": f"rule_fv valid, n={n}", "chosen_valid": row["valid_selection"]["best"],
                      "other_run": "k_sweep (60 fresh valid, seed 7)" + (" on the exact-CIE fv_state.pt" if src == "exact" else ""),
                      "other_layer": int(ksr.layer), "other_valid": row["k_sweep"]["valid_best"],
                      "chosen_set_acc_at_other_layer": None, "abs_layer_diff": abs(int(ksr.layer) - int(h["layer"]))})
    rows.append(row)
for kk, col in ((10, "top10_overlap"), (80, "top80_overlap")):
    ov = len({tuple(x) for x in hs[f"fvk:constant:exact{kk}"]["heads"]} & {tuple(x) for x in hs[f"fvk:constant:atp{kk}"]["heads"]})
    check(ov == round(eva[col] * kk), f"exact vs AtP top-{kk} overlap {ov} matches exact_vs_atp.csv")

# ---------------- flags ----------------
for r in rows:
    fl = []
    vs = r.get("valid_selection")
    if r.get("extracted") and vs:
        d = vs.get("delta_items")
        if d is not None:
            if d == 0:
                fl.append(f"tie: {vs['n_layers_sharing_best']} layers share the best count")
            elif d == 1:
                fl.append(f"near-tie: L{vs['second']['layers'][0]} one item lower")
            if d <= 1 and vs["layer_gap_to_second"] >= 5:
                fl.append(f"runner-up {vs['layer_gap_to_second']} layers away")
        if vs["best"]["k"] <= vs["none"]["k"]:
            fl.append("best layer no better than no injection")
        ks = r.get("k_sweep")
        if ks and ks["layer"] != r["layer"]:
            fl.append(f"k_sweep: L{ks['layer']} (Δl = {abs(ks['layer'] - r['layer'])})")
    r["flags"] = fl
    r["near_tie"] = bool(vs and vs.get("delta_items") is not None and vs["delta_items"] <= 1)
    r["layer_differs_between_runs"] = bool(r.get("k_sweep") and r["k_sweep"]["layer"] != r.get("layer"))


# ---------------- markdown ----------------
def pct(x):
    return f"{100 * x:.0f}%"


def ci(a):
    return f"{a['k']}/{a['n']} = {pct(a['p'])} [{100 * a['lo']:.0f}, {100 * a['hi']:.0f}]"


def frac(a):
    return f"{a['k']}/{a['n']} = {pct(a['p'])}"


def layers_txt(ls, maxn=3):
    s = ", ".join(f"L{l}" for l in ls[:maxn])
    return s + (f" (+{len(ls) - maxn})" if len(ls) > maxn else "")


def nmean_txt(r):
    if r["family"] == "v2" and r["vector"].endswith("pooled"):
        return "4×100"
    if r["n_mean"] is not None:
        return f"{r['n_mean']}" + ("*" if r["n_mean_status"].startswith("inferred") else "")
    return f"n/s (≈{r['n_mean_predictive']['median']:.0f})"


def ncie_txt(r):
    if r["family"] == "v2" and (r["vector"].endswith("pooled") or "@pooledheads" in r["vector"]):
        return "4×40"
    return str(r["n_cie"])


def gap_txt(vs):
    d = vs.get("delta_items")
    if d is None:
        return "n/a"
    return f"{d} (p = 1)" if d <= 1 else f"{d} (p ≥ {vs['p_sign_min']:.2g})"


def cie_txt(c):
    return "AtP" if c == "atp" else "exact"


def vec_row(r, name):
    vs = r["valid_selection"]
    sec = vs["second"]
    return (f"| {r['model']} | {name} | {cie_txt(r['cie'])} | {r['k']} | {r['layer']}/{r['L']} = {r['l_over_L']:.2f} | "
            f"{r['norm']:.1f} | {nmean_txt(r)} | {ncie_txt(r)} | {r['n_sel']} | {frac(vs['none'])} | "
            f"L{vs['best']['layer']}: {ci(vs['best'])} | {layers_txt(sec['layers'])}: {frac(sec)} | {gap_txt(vs)} | "
            f"{'; '.join(r['flags'])} |")


HDR = ("| Model | Vector | CIE | k | l/L | norm | n mean | n CIE | n sel | valid: none | valid: best layer [95% CI] | "
       "valid: 2nd-best layer(s) | best − 2nd, items (min p) | flags |")
SEP = "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"

v1rows = [r for r in rows if r["family"] == "v1"]
v2rows = [r for r in rows if r["family"] == "v2"]
hsrows = [r for r in rows if r["family"] == "headsel"]
ext = [r for r in rows if r.get("extracted")]
main = [r for r in ext if not r.get("extra") and r["vector"] != "fvk:constant:atp10"]   # the vectors the task lists
swept = [r for r in main if r["valid_selection"].get("delta_items") is not None]
near = [r for r in swept if r["near_tie"]]
nogain = [r for r in ext if r["valid_selection"]["best"]["k"] <= r["valid_selection"]["none"]["k"]]
kdiff = [c for c in cross if c["abs_layer_diff"] > 0]
far = [c for c in kdiff if c["abs_layer_diff"] >= 5]
odd = [r for r in main if not (0.4 <= r["l_over_L"] <= 0.8)]
rest = [r for r in main if r not in odd]
k10 = [r for r in main if r["k"] == 10]
p32 = next(r for r in v1rows if r["model"] == "32B" and r["vector"] == "progression")
c7 = next(r for r in v1rows if r["model"] == "7B" and r["vector"] == "copy")
ar = [r for r in v1rows if r["vector"] == "arithmetic" and r.get("extracted")]
ex80 = next(r for r in hsrows if r["vector"] == "fvk:constant:exact80")
pmax_row = max((r for r in v1rows if r.get("extracted") and r["n_mean"] is not None),
               key=lambda r: r["n_mean_predictive"]["P_train_solved_le_99"])
pmax = pmax_row["n_mean_predictive"]["P_train_solved_le_99"]
n_v1 = len([r for r in v1rows if r.get("extracted")])
n_v2 = len([r for r in v2rows if not r["extra"]])
v1_sel = [r["n_sel"] for r in v1rows if r.get("extracted") and r["vector"] != "arithmetic"]
v2_sel = [r["n_sel"] for r in v2rows if not r["vector"].endswith("pooled")]
v2_pool = [r["n_sel"] for r in v2rows if r["vector"].endswith("pooled")]
k80 = {r["cie"]: r for r in hsrows if r["k"] == 80}

md = ["# 规则向量参数表（附录用，p7 / vector_params，2026-11-09）\n"]
md.append(f"- 共 {n_v1} 个 v1 向量（7B 没有提取 arithmetic）、{n_v2} 个 v2 向量、2 个 32B constant 精确 CIE 向量（另附留出重测也用到的 "
          f"{len(v2rows) - n_v2} 个 v2 向量和 32B AtP k=80）。3B / 7B / 14B 用逐头精确 CIE 选头，32B 用 AtP；k 都是 10，精确 CIE 那组另有 k=80。")
md.append(f"- 注入层：{len(rest)} 个向量在 l/L = {min(r['l_over_L'] for r in rest):.2f}–{max(r['l_over_L'] for r in rest):.2f}；"
          f"例外是 " + "、".join(f"{r['model']} {V1_SHORT.get(r['vector'], r['vector'])}（第 {r['layer']} 层，{r['l_over_L']:.2f}）" for r in odd) +
          f"。k=10 向量的范数 {min(r['norm'] for r in k10):.1f}–{max(r['norm'] for r in k10):.1f}（最大的是 32B 的 +k 向量），"
          f"32B constant k=80 的向量是 {k80['exact']['norm']:.1f}（精确 CIE）和 {k80['atp']['norm']:.1f}（AtP）。")
md.append(f"- 样本量：head means 100 题（v1 的 100 是推出来的；arithmetic 是 train 里答对的全部题，数没存，3B / 14B / 32B 估计约 "
          + " / ".join(f"{r['n_mean_predictive']['median']:.0f}" for r in ar) +
          f"）；CIE 用 v1 50 题、v2 每个 d 40 题；选层 v1 用 {min(v1_sel)}–{max(v1_sel)} 题，v2 每个 d 用 {min(v2_sel)}–{max(v2_sel)} 题、"
          f"合并的 {min(v2_pool)}–{max(v2_pool)} 题。arithmetic 的 CIE 和选层都只有 " + " / ".join(str(r["n_sel"]) for r in ar) + " 题。")
md.append(f"- 选层的并列：{len(swept)} 个有逐层扫描的向量里，{len(near)} 个最好层只比第二好层多 0–1 题。影响最大的是 32B 混合 d 的 progression："
          f"选在第 {p32['layer']} 层（{p32['valid_selection']['best']['k']}/{p32['n_sel']}），第 {p32['valid_selection']['second']['layers'][0]} 层是 "
          f"{p32['valid_selection']['second']['k']}/{p32['n_sel']}，换一批 valid 题（k_sweep）选第 {p32['k_sweep']['layer']} 层，留出重测用的是第 {p32['layer']} 层。"
          f"3B arithmetic 的最好层和不注入一样（{ar[0]['valid_selection']['best']['k']}/{ar[0]['n_sel']}），这一层是 argmax 在 7 个并列层里取的第一个。")
md.append(f"- 跨运行：srv0 和 srvA 的层、头、范数、`layer_sweep.csv` 逐位相同。k_sweep 用同样的向量在另一批 60 道 valid 题上重选，"
          f"{len(kdiff)}/{len(cross)} 个选了别的层，{len(kdiff) - len(far)} 个只差 1–4 层；差得远的是 32B progression（{p32['layer']} 对 "
          f"{p32['k_sweep']['layer']}）、7B copy（{c7['layer']} 对 {c7['k_sweep']['layer']}，这个向量在 valid 上最好也只有 "
          f"{c7['valid_selection']['best']['k']}/{c7['n_sel']}）和 32B 精确 CIE k=80（{ex80['layer']} 对 {ex80['k_sweep']['layer']}）。")
md.append("")
md.append("脚本 `p7/vector_params.py`（只读已有结果文件，没有跑模型），数值在 `stats/p7/vector_params.json`。\n")

md.append("## 怎么读这些表\n")
md.append("- **l/L**：l 是注入层序号（从 0 数，向量加在第 l 个 decoder 层的输出上、最后一个 token），L 是层数（3B 36、7B 28、14B 48、32B 64，"
          "由 `cie_constant.csv` 得到）。**norm** 是向量的 L2 范数，α=1 时注入的就是这个长度；留出重测里 v1 和精确 CIE 向量用 α=1，v2 用 α=1 和 3。")
md.append("- **n mean / n CIE / n sel**：算 head means 的提示数 / 算 CIE 并选头的提示数 / 选注入层的 valid 提示数。"
          "CIE 提示是选层提示的前 n CIE 个（同一个 valid 划分）。v1 的选层集合是 120 道 valid 题里完整上下文答对、而且造得出打乱提示的题；"
          "v2 是每个任务 80 道 valid 题里完整上下文答对的题，合并向量用四个任务的并集。")
msg = f"{pmax:.0e}"
md.append(f"- `*`：`rule_fv.py` 取 200 道 train 题里完整上下文答对的前 100 道算 head means，没记实际用了几道。"
          f"除 arithmetic 外，各规则 valid + test 的完整上下文准确率都 ≥ 90%；train 题和它们出自同一个生成器，"
          f"按 beta-binomial 预测（均匀先验），train 答对不到 100 道的概率最大是 {msg}"
          f"（{pmax_row['model']} {V1_SHORT[pmax_row['vector']]}），所以记 100。")
md.append("- `n/s (≈x)`：arithmetic 的 train 答对数没有存（日志和 `summary.json` 里没有，`fv_state.pt` 只存平均后的 means），"
          "要重跑模型才知道。≈ 后面是同样方法的预测中位数，预测区间见表 1 下面的小表；预测答对 ≥ 100 的概率最大 "
          f"{max(r['n_mean_predictive']['P_train_solved_ge_100'] for r in ar):.3f}，所以 n mean 基本就等于这个答对数。")
md.append("- **n sel 怎么来的**：`layer_sweep.csv` 里每个准确率都是“答对数 / n sel”。取所有层（和不注入）准确率的最小公分母，"
          "再用 `behavior.csv` 的 valid 完整上下文答对数、按原种子重建（`rpm_gen.py`，不用模型）的“造得出打乱提示的题数”做上下界，"
          "每个向量都只剩一个候选（脚本里断言）。v1 arithmetic 的 120 道 valid 题里有 "
          f"{MISSING['v1']['arithmetic']['valid']} 道造不出打乱提示，其他规则和 v2 的 valid 都是 0。")
md.append("- **valid: best / 2nd-best**：注入层扫描（v1 用 k=10 那一组）在选层提示上的准确率，[ ] 是 Wilson 95% 区间。"
          "最好层取第一个最大值，和原脚本的 `argmax` 一致（脚本里逐个核对）；第二好层是其余层里的最大值，并列时都列出。"
          "两层用的是同一批题，但只存了每层的准确率，没有逐题结果，所以没法做配对检验。"
          "括号里是精确符号检验 p 值的下界 2^(1−差)（不一致的题全部偏向最好层时取到），各行之间不做 Holm 校正。")
md.append("- **flags**：`tie` = 最好层和第二好层答对数相同；`near-tie` = 只差 1 题；`runner-up … layers away` = 并列的那一层离得 ≥ 5 层；"
          "`best layer no better than no injection` = 最好层的答对数不超过不注入；`k_sweep: L…` = `k_sweep.py` 用同一个向量"
          "（同一份 means、同一张 CIE 图、同样的 k；k=10 的 v1 向量范数逐个核对相同）在另一批 60 道 valid 题（seed 7）上选了别的层，"
          "Δl 是相差的层数。")
md.append("- v1、v2 向量在 srv0 和 srvA 两次运行里的层、头（连顺序）、范数和 `layer_sweep.csv` 逐位相同；留出重测（`stats_eval.py`）"
          "实际用的层逐个核对过，和表里一致。\n")

md.append("## 表 1：v1 规则向量（`rule_fv.py`，k = 10）\n")
md.append(HDR)
md.append(SEP)
for r in v1rows:
    if r.get("extracted"):
        md.append(vec_row(r, V1_SHORT[r["vector"]]))
    else:
        md.append(f"| {r['model']} | {V1_SHORT[r['vector']]} | not extracted | | | | | | | | | | | {r['reason']} |")
md.append("")
md.append("arithmetic 的 n mean（train 200 题里完整上下文答对的题数，没存；beta-binomial 预测，均匀先验）：\n")
md.append("| Model | valid + test 完整上下文答对 | 预测中位数 | 95% 预测区间 | P(≥ 100) |")
md.append("|---|---|---|---|---|")
for r in ar:
    q = r["n_mean_predictive"]
    s_ = r["valid_full_context"]["k"] + r["test_full_context"]["k"]
    md.append(f"| {r['model']} | {s_}/320 = {pct(s_ / 320)} | {q['median']:.0f} | [{q['q025']:.0f}, {q['q975']:.0f}] | "
              f"{q['P_train_solved_ge_100']:.1e} |")
md.append("")

md.append("## 表 2：v2 向量（`prog_succ.py`，k = 10）\n")
md.append("prog:d、plus:k 的 n mean、n CIE 来自运行日志（每个任务 100 / 40）。prog:pooled 的 means 是四个 d 各自 means 的等权平均（4×100），"
          "头按四个 d 的 CIE 合起来（4×40）选，注入层在四个任务 valid 的并集上选。表末标 extra 的是留出重测里也用到的另外 5 个 v2 向量"
          "（`@pooledheads` = 这个 d 自己的 means 放在 prog:pooled 的头上；plus:pooled 同 prog:pooled 的做法）。\n")
md.append(HDR)
md.append(SEP)
for r in [x for x in v2rows if not x["extra"]] + [x for x in v2rows if x["extra"]]:
    md.append(vec_row(r, r["vector"] + (" (extra)" if r["extra"] else "")))
md.append("")

md.append("## 表 3：32B constant，按精确 CIE 选头（`stats_eval.py --headsel_state`）\n")
md.append(f"head means 都是 v1 32B constant 那一份；精确 CIE 用 AtP 那 {int(eva.n_cie)} 个打乱提示逐头算（`exact_cie_check.py`），"
          f"和 AtP 头图的相关 r = {eva.r_atp_vs_exact:.2f}。注入层照 `rule_fv.py` 在 constant 的 {v1c['n_sel']} 道选层提示上选；"
          "`stats_eval.py` 只存了选中层和它的准确率，没有存逐层扫描，所以第二好层算不出来（AtP k=10 就是 v1 向量，扫描见表 1）。"
          "范数取 `k_sweep.csv` 里同一 k 的 `fv_norm`：k_sweep 用同一份 means、同一张 CIE 图、同样的前 k 个头，向量相同"
          "（AtP k=10 的 66.5 和 v1 向量的范数一致，已核对）。倒数第二列是 k_sweep 在另一批 60 道 valid 题上选的层。\n")
md.append("| Vector | CIE | k | top-k overlap with AtP | l/L | norm | n mean | n CIE | n sel | valid: none | valid: chosen layer [95% CI] | "
          "valid: 2nd-best | k_sweep (60 fresh valid): layer, acc | flags |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in hsrows:
    vs = r["valid_selection"]
    sec = vs.get("second")
    sec_txt = f"{layers_txt(sec['layers'])}: {frac(sec)} (gap {vs['delta_items']})" if sec else "n/a (not stored)"
    ks = r["k_sweep"]
    nm = {"fvk:constant:atp10": "AtP k=10 (= v1 vector)", "fvk:constant:exact10": "exact k=10",
          "fvk:constant:atp80": "AtP k=80 (extra)", "fvk:constant:exact80": "exact k=80"}[r["vector"]]
    ov = "—" if r["cie"] == "atp" else f"{r['overlap_with_atp_topk']}/{r['k']}"
    md.append(f"| {nm} | {cie_txt(r['cie'])} | {r['k']} | {ov} | {r['layer']}/{r['L']} = {r['l_over_L']:.2f} | {r['norm']:.1f} | "
              f"{nmean_txt(r)} | {r['n_cie']} | {r['n_sel']} | {frac(vs['none'])} | L{vs['best']['layer']}: {ci(vs['best'])} | {sec_txt} | "
              f"L{ks['layer']}: {frac(ks['valid_best'])} | {'; '.join(r['flags'])} |")
md.append("")

md.append("## 表 4：同一个向量在两次选层里选的层\n")
md.append("“选用的层”就是表 1、表 3 里的层，留出重测用的也是它；k_sweep 用同一个向量在另一批 60 道 valid 题上重选。"
          "倒数第二列是：在选用层那批 valid 题上，k_sweep 选的那一层的准确率（要有逐层扫描，所以只有 v1 向量有）。"
          "k_sweep 没有跑 arithmetic 和 v2 向量。\n")
md.append("| Model | Vector | k | CIE | chosen layer (selection set) | valid acc at chosen layer | k_sweep layer | k_sweep valid acc (n = 60) | "
          "chosen set: acc at k_sweep layer | layers apart |")
md.append("|---|---|---|---|---|---|---|---|---|---|")
for c in cross:
    o = c["chosen_set_acc_at_other_layer"]
    md.append(f"| {c['model']} | {c['vector']} | {c['k']} | {cie_txt(c['cie'])} | L{c['chosen_layer']} ({c['chosen_on']}) | "
              f"{frac(c['chosen_valid'])} | L{c['other_layer']} | {frac(c['other_valid'])} | {'n/a' if o is None else frac(o)} | "
              f"{c['abs_layer_diff']} |")
md.append("")
md.append("参考：`prog_resplit.py` 在按矩阵互不重叠的新划分上重新提取的 progression 向量（头和 means 都重新算）选的层"
          "（`results/srvA_1108/*/prog_resplit/meta.json`）：" +
          "；".join(f"{c['model']} 混合 d 的 `fv:progression` 第 {c['layers']['fv:progression']} 层，prog:pooled 第 {c['layers']['prog:pooled']} 层，"
                   f"prog:d（−2 / −1 / +1 / +2）第 {' / '.join(str(c['layers'][f'prog:{d}']) for d in DS)} 层" for c in ctx_resplit) +
          f"。32B 重新提取的混合 d 向量选在第 {ctx_resplit[-1]['layers']['fv:progression']} 层。\n")

md.append("## 核对\n")
md.append(f"{len(CHECKS)} 项核对，失败 {len(FAILS)} 项" + ("" if not FAILS else "：" + "；".join(FAILS)) +
          f"；另有 {NCOUNT[0]} 个存下来的准确率逐个核对是“整数 / n”。核对内容：按原种子重建的提示和 16 份 `config.json`（4 个规模 × v1/v2 × srv0/srvA）"
          "里存的第一道测试题逐字相同；srv0 和 srvA 的参数、层、头、范数、`layer_sweep.csv` 相同；存的注入层是 valid 扫描的第一个最大值；"
          "v1 的头是 `cie_<rule>.csv` 的前 10 个；精确 CIE 的头是 `cie_constant_exact.csv` 的前 k 个，和 AtP 的重合数与 `exact_vs_atp.csv` 一致；"
          "k_sweep 在 k=10 的范数等于 v1 向量的范数；留出重测用的层和表里一致。\n")

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "vector_params.md"), "w") as f:
    f.write("\n".join(md) + "\n")


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


J = {"generated": "2026-11-09", "script": "p7/vector_params.py",
     "conventions": {
         "layer": "0-based index of the decoder layer whose output receives the vector at the last token; l_over_L = layer / L",
         "norm": "L2 norm of the vector in the residual stream (alpha = 1)",
         "n_mean": "prompts averaged for the head means; v1 = min(100, #train items solved in full context), count not logged by rule_fv.py",
         "n_cie": "prompts for the CIE ranking (first n_cie of the selection prompts); pooled v2 = four per-d sets concatenated",
         "n_sel": "valid prompts for the layer choice; read off the denominators of layer_sweep.csv, bounded by behavior.csv and the rebuilt data",
         "valid_selection": "accuracy (Wilson 95%) on the selection prompts; best = first argmax; delta_items = best count - second-best count",
         "p_sign_min": "smallest two-sided exact sign-test p reachable with that gap, 2^(1-delta) (1 for delta <= 1); a bound, no test, no Holm family",
         "near_tie": "delta_items <= 1",
         "layer_differs_between_runs": "k_sweep.py (same vector, 60 fresh valid prompts, seed 7) picked another layer at the same k",
         "task_vectors": "family v1 (all), v2 with extra = false, headsel exact10 / exact80; extra = also used in the held-out run"},
     "models": models,
     "rebuilt_missing_corrupted": MISSING,
     "summary": {"n_vectors_with_sweep": len(swept), "near_ties": [[r["model"], r["vector"], r["valid_selection"]["delta_items"]] for r in near],
                 "best_not_above_none": [[r["model"], r["vector"]] for r in nogain],
                 "k_sweep_layer_differs": [[c["model"], c["vector"], c["chosen_layer"], c["other_layer"]] for c in kdiff],
                 "n_cross_run_comparisons": len(cross)},
     "vectors": rows,
     "cross_run_layers": cross,
     "context_prog_resplit": ctx_resplit,
     "checks": {"n": len(CHECKS), "failed": FAILS, "n_count_checks": NCOUNT[0], "all": CHECKS}}
with open(os.path.join(OUT, "vector_params.json"), "w") as f:
    json.dump(clean(J), f, indent=1, ensure_ascii=False)

print(f"{len(rows)} vector rows ({len(main)} listed in the task), {len(cross)} cross-run comparisons, "
      f"{len(CHECKS)} checks + {NCOUNT[0]} count checks, {len(FAILS)} failed")
print(f"near-ties (delta <= 1) among {len(swept)} swept task vectors: {[(r['model'], r['vector'], r['valid_selection']['delta_items']) for r in near]}")
print(f"best <= none on valid: {[(r['model'], r['vector']) for r in nogain]}")
print(f"k_sweep layer differs: {[(c['model'], c['vector'], c['chosen_layer'], c['other_layer']) for c in kdiff]}")
print("wrote", os.path.join(OUT, "vector_params.md"), "and vector_params.json")
