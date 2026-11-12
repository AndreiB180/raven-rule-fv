"""One table across model sizes: python scale_summary.py <results root> <out.csv>

Reads, for every size, v1_K2/{behavior,recovery}.csv, v2_prog_succ/cross.csv, v2_transplant/transplant_summary.csv,
v2_transplant/voe.json and v2_position_patch/patch.npz. 3B lives in the root itself, the others in <root>/<model>/.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

root, out = sys.argv[1], sys.argv[2]
SIZES = [("3B", "."), ("7B", "Qwen2.5-7B"), ("14B", "Qwen2.5-14B"), ("32B", "Qwen2.5-32B")]
DS = ["-2", "-1", "+1", "+2"]
rows = {}
for name, sub in SIZES:
    d = os.path.join(root, sub)
    if not os.path.exists(os.path.join(d, "v2_transplant", "transplant_summary.csv")):
        continue
    r = {}
    b = pd.read_csv(os.path.join(d, "v1_K2", "behavior.csv")).set_index("rule")
    for k in ("constant", "progression", "distribute_three", "arithmetic"):
        r[f"full acc {k}"] = b.loc[k, "full"]
    rec = pd.read_csv(os.path.join(d, "v1_K2", "recovery.csv"))
    rec = rec[rec.context == "corrupted"]
    for k in ("constant", "distribute_three", "progression"):
        g = rec[rec.target_rule == k].set_index("vector").acc
        if f"fv:{k}" not in g:
            continue
        r[f"{k}: none"] = g["none"]
        r[f"{k}: own FV"] = g[f"fv:{k}"]
        r[f"{k}: own FV, shared heads"] = g.get(f"shared:{k}", np.nan)
        r[f"{k}: random heads"] = g[[i for i in g.index if i.startswith("ctrl:random")]].mean()
        others = [i for i in g.index if i.startswith("fv:") and i not in (f"fv:{k}", "fv:copy")] + ["ctrl:mean_of_rules"]
        r[f"{k}: best other vector"] = g[[i for i in others if i in g]].max()
    r["constant: copy FV"] = rec[(rec.target_rule == "constant") & (rec.vector == "fv:copy")].acc.mean()
    c = pd.read_csv(os.path.join(d, "v2_prog_succ", "cross.csv"))
    c = c[c.alpha == 3.0]
    acc = lambda v, t: c[(c.vector == v) & (c.target == t)].acc.mean()
    r["prog by d: own (mean of 4 d)"] = np.mean([acc(f"prog:{x}", f"prog:{x}") for x in DS])
    r["prog by d: pooled vector (mean of 4 d)"] = np.mean([acc("prog:pooled", f"prog:{x}") for x in DS])
    r["prog by d: none (mean of 4 d)"] = np.mean([acc("none", f"prog:{x}") for x in DS])
    r["+k vector -> prog, same d (mean)"] = np.mean([acc(f"plus:{x}", f"prog:{x}") for x in DS])
    r["prog vector -> +k, same k (mean)"] = np.mean([acc(f"prog:{x}", f"plus:{x}") for x in DS])
    r["prog vector -> +k, other k (mean)"] = np.mean([acc(f"prog:{x}", f"plus:{y}") for x in DS for y in DS if x != y])
    t = pd.read_csv(os.path.join(d, "v2_transplant", "transplant_summary.csv"))
    tv = lambda ctx, iv, a, col: t[(t.context == ctx) & (t.intervention == iv) & (t.alpha == a)][col].iloc[0]
    r["transplant greyed: +dist3 a=2 -> dist3"] = tv("corrupted", "add_dist3", 2.0, "rate_dist3")
    r["transplant greyed: +prog a=3 -> prog"] = tv("corrupted", "add_prog", 3.0, "rate_prog")
    r["transplant greyed: random a=3 -> prog"] = tv("corrupted", "random", 3.0, "rate_prog")
    for a in (0.5, 2.0):
        r[f"transplant K=2: head swap a={a:g} -> prog"] = tv("full_K2", "swap", a, "rate_prog")
    r["transplant K=2: best head swap -> prog"] = t[(t.context == "full_K2") & (t.intervention == "swap")].rate_prog.max()
    r["transplant K=2: swap const means (ctrl, max)"] = t[(t.context == "full_K2") & (t.intervention == "swap_const")].rate_prog.max()
    r["transplant K=2: random heads (ctrl, max over a<=4)"] = t[(t.context == "full_K2") & (t.intervention == "swap_rand") & (t.alpha <= 4)].rate_prog.max()
    r["transplant K=2: best diff vector -> prog"] = t[(t.context == "full_K2") & (t.intervention == "diff")].rate_prog.max()
    r["transplant K=2: +prog a=6 -> prog"] = tv("full_K2", "add_prog", 6.0, "rate_prog")
    v = json.load(open(os.path.join(d, "v2_transplant", "voe.json")))["items"]
    r["VoE swap a=0.5: prog fill more surprising"] = np.mean([i["final"]["swap_prog"]["prog"] > i["final"]["swap_prog"]["dist3"] for i in v])
    va2 = os.path.join(d, "v2_transplant", "voe_a2.json")
    if os.path.exists(va2):
        v2 = json.load(open(va2))["items"]
        r["VoE swap a=2: prog fill more surprising"] = np.mean([i["final"]["swap_prog"]["prog"] > i["final"]["swap_prog"]["dist3"] for i in v2])
        r["VoE swap a=2: median bits, dist3 fill / prog fill"] = f'{np.median([i["final"]["swap_prog"]["dist3"] for i in v2]):.1f} / {np.median([i["final"]["swap_prog"]["prog"] for i in v2]):.1f}'
    r["VoE none: median bits, dist3 fill / prog fill"] = f'{np.median([i["final"]["none"]["dist3"] for i in v]):.1f} / {np.median([i["final"]["none"]["prog"] for i in v]):.1f}'
    ks = os.path.join(d, "k_sweep", "k_sweep.csv")
    if os.path.exists(ks):
        kk = pd.read_csv(ks)
        for rule in ("constant", "copy", "distribute_three"):
            g = kk[kk.rule == rule].set_index("k")
            r[f"k sweep {rule}: k=10 / 20 / 80"] = " / ".join(f"{g.test_fv.get(x, np.nan):.2f}" for x in (10, 20, 80))
    Z = np.load(os.path.join(d, "v2_position_patch", "patch.npz"))
    gr = [str(x) for x in Z["groups"]]
    for k in ("constant", "progression", "distribute_three"):
        PG, pc, pr = Z[f"{k}__PG"], Z[f"{k}__p_clean"], Z[f"{k}__p_cor"]
        R = (PG.mean(0) - pr.mean()) / (pc.mean() - pr.mean())
        f = R[:, gr.index("final_token")]
        L = len(f)
        r[f"{k}: layer where final token >= 0.5"] = f"{int(np.argmax(f >= 0.5))}/{L} ({np.argmax(f >= 0.5) / L:.2f})"
    rows[name] = r
df = pd.DataFrame(rows)
df.to_csv(out)
fmt = df.map(lambda x: f"{x:.2f}" if isinstance(x, (float, np.floating)) else x)
md = ["| | " + " | ".join(fmt.columns) + " |", "|---|" + "---|" * len(fmt.columns)]
md += ["| " + i + " | " + " | ".join(str(x) for x in fmt.loc[i]) + " |" for i in fmt.index]
open(out.replace(".csv", ".md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
