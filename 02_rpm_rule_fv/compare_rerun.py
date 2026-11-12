"""Compare a rerun of rule_fv.py / prog_succ.py (srvA, 11/08) with the original srv0 run of the same model.
usage: python compare_rerun.py <old model dir> <new model dir>     (each holding v1_K2/ and v2_prog_succ/)
Prints: same heads / injection layers / extracted rules?, vector norms, and the largest absolute differences in
the behaviour, recovery, layer-sweep, cross-injection and transplant tables (rows matched on their keys).
"""
import json
import os
import sys

import pandas as pd

old, new = sys.argv[1], sys.argv[2]
out = []


def show(s):
    print(s)
    out.append(s)


def cmp_csv(rel, keys, cols):
    a, b = pd.read_csv(os.path.join(old, rel)), pd.read_csv(os.path.join(new, rel))
    m = a.merge(b, on=keys, how="outer", suffixes=("_old", "_new"), indicator=True)
    miss = int((m._merge != "both").sum())
    m = m[m._merge == "both"]
    for c in cols:
        d = (m[f"{c}_old"] - m[f"{c}_new"]).abs()
        i = d.idxmax() if len(d) and d.notna().any() else None
        where = "" if i is None or d[i] == 0 else " at " + ", ".join(f"{k}={m.loc[i, k]}" for k in keys)
        show(f"  {rel} {c}: rows {len(m)}, unmatched {miss}, differ {int((d > 1e-9).sum())}, max |diff| {d.max():.4f}{where}")


s_old = json.load(open(os.path.join(old, "v1_K2", "summary.json")))
s_new = json.load(open(os.path.join(new, "v1_K2", "summary.json")))
show(f"v1 extracted: old {s_old['extracted']} | new {s_new['extracted']}")
show(f"v1 best layer: old {s_old['best_layer']} | new {s_new['best_layer']}")
same_heads = {r: s_old["heads"][r] == s_new["heads"].get(r) for r in s_old["heads"]}
show(f"v1 top-10 heads identical (same order): {same_heads}")
show(f"v1 shared heads identical: {s_old['shared_heads'] == s_new['shared_heads']}")
show("v1 FV norm old/new: " + ", ".join(f"{r} {s_old['fv_norm'][r]:.3f}/{s_new['fv_norm'].get(r, float('nan')):.3f}" for r in s_old["fv_norm"]))
show(f"v1 gpu: old {s_old.get('gpu')} | new {s_new.get('gpu')}; elapsed old {s_old.get('elapsed_s', 0) / 60:.1f} min | new {s_new.get('elapsed_s', 0) / 60:.1f} min")
cmp_csv("v1_K2/behavior.csv", ["rule"], ["full", "corrupted", "zero"])
cmp_csv("v1_K2/recovery.csv", ["target_rule", "vector", "context"], ["acc"])
cmp_csv("v1_K2/layer_sweep.csv", ["rule", "k", "layer"], ["valid_acc"])
cmp_csv("v1_K2/ambiguous.csv", ["pair", "context", "vector"], ["rate_rule", "rate_alt"])
cmp_csv("v1_K2/transplant_dose.csv", ["pair", "injected", "alpha"], ["rate_alt", "p_alt_mean"])

h_old = json.load(open(os.path.join(old, "v2_prog_succ", "heads.json")))
h_new = json.load(open(os.path.join(new, "v2_prog_succ", "heads.json")))
show(f"v2 best layer differs for: {[t for t in h_old['best_layer'] if h_old['best_layer'][t] != h_new['best_layer'].get(t)]}")
show(f"v2 heads differ for: {[t for t in h_old['heads'] if not t.startswith(('v1:', 'antonym')) and h_old['heads'][t] != h_new['heads'].get(t)]}")
cmp_csv("v2_prog_succ/behavior.csv", ["task"], ["full", "corrupted", "zero"])
cmp_csv("v2_prog_succ/cross.csv", ["target", "vector", "alpha"], ["acc"])
cmp_csv("v2_prog_succ/transplant.csv", ["K", "vector", "alpha"], ["rate_prog", "rate_dist3"])
cmp_csv("v2_prog_succ/layer_sweep.csv", ["vector", "layer"], ["valid_acc"])
if len(sys.argv) > 3:
    open(sys.argv[3], "w").write("\n".join(out) + "\n")
