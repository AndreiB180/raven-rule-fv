"""Shared loading and helpers for stats_attr.py and stats_dist3.py (11/10, after the independent review).

load_items(run)    items.csv.gz with acc (full-vocabulary top-1), dom_acc (answer strictly first among the target
                   attribute's candidates, margin > 0), dom_tie (ties at the top share credit: 1/k), margin, and the
                   per-item features below (recorded by attr_fv.py since 11/10; regenerated here for older runs)
features(run)      regenerate the run's test items (config.json args; CPU, no model) and compute rpm_attr.item_features:
                   n_cue (cue rows in the shots), has_lookup, lookup, ctx_first, col0_other, q0, q1; the target matrix is
                   checked against the saved items row by row; cached as features.csv.gz in the run directory
e4_table(run, sub) transplant_items.csv.gz with the target matrix and query row per item (replayed for legacy runs)
"""
import json
import os
import random
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rpm_attr as A  # noqa: E402
import e4_items as E  # noqa: E402

LP = [f"lp{j}" for j in range(17)]
B = 2000


def features(run):
    f = os.path.join(run, "features.csv.gz")
    if os.path.exists(f):
        return pd.read_csv(f, dtype={"tmat": str})
    cfg = json.load(open(os.path.join(run, "config.json")))["args"]
    rows = []
    for t in cfg["tasks"].split(","):
        data, _ = A.build_task_data(t, n=(("train", cfg["n_train"]), ("valid", cfg["n_valid"]), ("test", cfg["n_test"])),
                                    mode=cfg["mode"], K=cfg["K"], fmt=cfg["fmt"], seed=cfg["seed"],
                                    n_multi_test=cfg["n_multi_test"], no_cue_test=cfg.get("no_cue_test", False))
        sets = [("test", data["test"]), ("test_multi", data.get("test_multi", []))]
        if cfg.get("swap_fmt") and A.parse_task(t)[1] != "shape":
            sd, _ = A.build_task_data(t, n=(("test", cfg["n_test"]),), mode=cfg["mode"], K=cfg["K"], fmt=cfg["swap_fmt"],
                                      seed=cfg["seed"], no_cue_test=cfg.get("no_cue_test", False))
            sets.append(("test_swap", sd["test"]))
        for split, its in sets:
            for n, it in enumerate([i for i in its if i["corrupted"] is not None]):
                ft = A.item_features(it)
                rows.append({"target": t, "split": split, "item": n, "tmat_regen": it["tmat"], "n_cue": ft["n_cue"],
                             "has_lookup": ft["has_lookup"], "lookup": ft["lookup"], "ctx_first0": ft["ctx_first"][0],
                             "ctx_first1": ft["ctx_first"][1], "col0_other": ";".join(map(str, ft["col0_other"])),
                             "q0": ft["q0"], "q1": ft["q1"]})
    out = pd.DataFrame(rows)
    out.to_csv(f, index=False, compression="gzip")
    return out


def load_items(run, full_correct_only=True):
    df = pd.read_csv(os.path.join(run, "items.csv.gz"), dtype={"tmat": str})
    lp = df[LP].to_numpy()
    ans = df.ans_col.to_numpy().astype(int)
    dom = np.zeros_like(lp, dtype=bool)
    dom[ans >= 10, 10:] = True
    dom[ans < 10, :10] = True
    i = np.arange(len(df))
    oth = np.where(dom, lp, -np.inf)
    oth[i, ans] = -np.inf
    df["margin"] = lp[i, ans] - oth.max(1)
    df["acc"] = df.correct.astype(bool).astype(float)
    df["dom_acc"] = (df.margin > 0).astype(float)
    top = np.where(dom, lp, -np.inf).max(1)
    k = (np.where(dom, lp, -np.inf) == top[:, None]).sum(1)
    df["dom_tie"] = np.where(df.margin > 0, 1.0, np.where(df.margin == 0, 1.0 / k, 0.0))
    ft = features(run)
    keys = ["target", "split", "item"]
    drop = [c for c in ("n_cue", "has_lookup") if c in df.columns]
    df = df.drop(columns=drop).merge(ft, on=keys, how="left")
    bad = df.tmat.notna() & df.tmat_regen.notna() & (df.tmat != df.tmat_regen)
    if bad.any():
        raise SystemExit(f"{run}: regenerated items differ from the saved ones ({int(bad.sum())} rows)")
    if full_correct_only:
        df = df[df.full_correct.astype(bool)]
    return df


def gate_gain(run):
    ls = pd.read_csv(os.path.join(run, "layer_sweep.csv"))
    return {t: float(g.acc.max() - g.base.iloc[0]) for t, g in ls.groupby("task")} if len(ls) else {}


def e4_table(run, sub=""):
    d = os.path.join(run, sub) if sub else run
    f = os.path.join(d, "transplant_items.csv.gz")
    if not os.path.exists(f):
        return None
    ti = pd.read_csv(f, dtype={"tmat": str, "qset": str})
    if "tmat" not in ti.columns:                          # legacy run: replay the items to get the matrices
        vt = set(json.load(open(os.path.join(run, "summary.json")))["extracted"])
        rng = random.Random(7)
        rep = []
        for attr in A.NUMERIC:
            if A.task_name("distribute_three", attr) not in vt:
                continue
            for n, it in enumerate(E.legacy_items(rng, attr, 100, vec_tasks=vt)):
                rep.append({"attr": attr, "item": n, "d_rep": it["d"], "tmat": it["tmat"], "qset": it["qset"]})
        ti = ti.merge(pd.DataFrame(rep), on=["attr", "item"], how="left")
        if (ti.d != ti.d_rep).any():
            raise SystemExit(f"{f}: replayed E4 items do not match (d differs)")
        ti = ti.drop(columns=["d_rep"])
    ti["prog"] = (ti.pick == "prog").astype(float)
    return ti


# ---------------- statistics ----------------
def strat(groups, rng):
    """Equal-weight mean over groups (arrays), bootstrap within groups."""
    groups = [np.asarray(g, float) for g in groups if len(g)]
    if not groups:
        return np.nan, np.nan, np.nan
    m = np.mean([g.mean() for g in groups])
    bs = np.zeros(B)
    for g in groups:
        bs += g[rng.integers(0, len(g), (B, len(g)))].mean(1)
    bs /= len(groups)
    return m, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def cluster_boot(values, clusters, rng):
    """Mean of item values, bootstrap over clusters (all items of a drawn cluster go in)."""
    v = pd.Series(np.asarray(values, float)).groupby(np.asarray(clusters))
    sums, cnts = v.sum().to_numpy(), v.count().to_numpy()
    idx = rng.integers(0, len(sums), (B, len(sums)))
    bs = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.asarray(values, float).mean()), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def signflip_p(values, clusters, rng, n_mc=20000):
    """Two-sided sign-flip test on cluster means (exact when there are at most 16 clusters with a non-zero mean)."""
    m = pd.Series(np.asarray(values, float)).groupby(np.asarray(clusters)).mean().to_numpy()
    m = m[m != 0]
    if len(m) == 0:
        return 1.0
    obs = abs(m.mean())
    if len(m) <= 16:
        signs = np.array(np.meshgrid(*[[-1, 1]] * len(m))).reshape(len(m), -1).T
    else:
        signs = rng.choice([-1, 1], (n_mc, len(m)))
    null = np.abs((signs * m).mean(1))
    return float((null >= obs - 1e-12).mean())


def sign_p(d):
    d = np.asarray(d, float)
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    return stats.binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0


def fmt_ci(t, signed=True):
    if t is None or np.isnan(t[0]):
        return "–"
    f = (lambda x: f"{100 * x:+.0f}") if signed else (lambda x: f"{100 * x:.0f}")
    return f"{f(t[0])} [{f(t[1])}, {f(t[2])}]"


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"
