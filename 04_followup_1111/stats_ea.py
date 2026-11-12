"""E-A statistics (CPU): damage matrix of the head ablations.  python stats_ea.py   -> results/EA_summary.{csv,md}
Only items the model answers correctly without intervention. Per (model, target task, head set, replacement):
accuracy after ablation, accuracy with same-layer random heads (mean of the random sets), drop of the logit margin,
and the paired difference (ablation - random heads) with a bootstrap interval over items."""
import json
import os

import numpy as np
import pandas as pd

from stats_common import MODELS, RES, SHORT, add_metrics, boot_mean, ci, pct, sign_p

rows = []
for m in MODELS:
    f = os.path.join(RES, m, "EA_ablate", "items.csv.gz")
    if not os.path.exists(f):
        continue
    df = add_metrics(pd.read_csv(f))
    for task, g in df.groupby("task", sort=False):
        C = g.pivot(index="item", columns="cond", values="correct")
        M = g.pivot(index="item", columns="cond", values="margin")
        n_all = len(C)
        keep = C.index[C["clean"].astype(bool)]
        C, M = C.loc[keep].astype(float), M.loc[keep]
        if len(keep) == 0:
            continue
        cor_acc = C["corrupted_prompt"].mean() if "corrupted_prompt" in C else np.nan
        cor_dm = (M["clean"] - M["corrupted_prompt"]).mean() if "corrupted_prompt" in M else np.nan
        sets = sorted({c.rsplit("|", 2)[0] for c in C.columns if c.endswith("|fv")})
        for s in sets:
            for mode in ("cor", "alt"):
                fvc = f"{s}|{mode}|fv"
                rc = [c for c in C.columns if c.startswith(f"{s}|{mode}|rand")]
                d_acc = (1 - C[fvc]) - (1 - C[rc]).mean(axis=1)                    # extra accuracy loss vs random heads
                dm_fv, dm_r = M["clean"] - M[fvc], (M["clean"] - M[rc].mean(axis=1))
                a = boot_mean(d_acc.values, m, task, s, mode, "acc")
                b = boot_mean((dm_fv - dm_r).values, m, task, s, mode, "margin")
                rule, k = s.split("|")
                rows.append({"model": m, "task": task, "heads": rule, "k": int(k[1:]), "mode": mode, "n": len(keep), "n_all": n_all,
                             "acc_ablate": C[fvc].mean(), "acc_rand": C[rc].mean().mean(), "acc_rand_min": C[rc].mean().min(),
                             "dacc_vs_rand": a[0], "dacc_lo": a[1], "dacc_hi": a[2], "p_sign": sign_p(d_acc.values),
                             "dmargin_ablate": dm_fv.mean(), "dmargin_rand": dm_r.mean(),
                             "dmargin_vs_rand": b[0], "dmargin_lo": b[1], "dmargin_hi": b[2],
                             "acc_corrupted_prompt": cor_acc, "dmargin_corrupted_prompt": cor_dm})
out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, "EA_summary.csv"), index=False)
md = ["# E-A 消融：损伤矩阵（`stats_ea.py` 生成）", "",
      "只算不干预时答对的题。格子：消融后的准确率（同层随机头 5 组的平均）；括号后是 margin 下降“消融 − 随机头”（nats）[95% bootstrap]。",
      "行 = 被消融的头属于哪条规则，列 = 题目是哪条规则。cor = 换成本任务打乱提示上的均值，alt = 换成另一条规则完整提示上的均值。", ""]
TASKS = ["constant", "distribute_three", "copy", "prog:-2", "prog:-1", "prog:+1", "prog:+2"]
for m in out.model.unique():
    o = out[out.model == m]
    meta = json.load(open(os.path.join(RES, m, "EA_ablate", "meta.json")))
    ns = o.groupby("task").n.first()
    na = o.groupby("task").n_all.first()
    md += [f"## {SHORT[m]}", "", "题数（答对 / 全部留出题）：" + "，".join(f"{t} {ns[t]}/{na[t]}" for t in TASKS if t in ns.index) +
           f"；用时 {meta['elapsed_s'] / 60:.0f} 分钟，{meta['gpu']} 号卡。", "",
           "打乱提示本身（参照）：" + "，".join(f"{t} {pct(o[o.task == t].acc_corrupted_prompt.iloc[0])}" for t in TASKS if t in ns.index), ""]
    for mode in ("cor", "alt"):
        for k in sorted(o.k.unique()):
            x = o[(o["mode"] == mode) & (o.k == k)]
            if x.empty:
                continue
            ts = [t for t in TASKS if t in set(x.task)]
            md += [f"**{mode}，k={k}**", "", "| 被消融的头 \\ 题目 | " + " | ".join(ts) + " |", "|---|" + "---|" * len(ts)]
            for h in x.heads.unique():
                cells = []
                for t in ts:
                    r = x[(x.heads == h) & (x.task == t)]
                    if r.empty:
                        cells.append("")
                        continue
                    r = r.iloc[0]
                    cells.append(f"{pct(r.acc_ablate)}（{pct(r.acc_rand)}）；{ci(r.dmargin_vs_rand, r.dmargin_lo, r.dmargin_hi, 1, 2)}")
                md.append(f"| {h} | " + " | ".join(cells) + " |")
            md.append("")
open(os.path.join(RES, "EA_summary.md"), "w").write("\n".join(md))
print(out.groupby(["model", "mode", "k"]).size())
