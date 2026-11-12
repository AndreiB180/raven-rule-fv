"""Key first-stage numbers side by side for several models (11/09, P3: Llama-3.1-8B vs Qwen2.5-7B / 14B).

Reads only files already produced locally: stats/stats.json (written by stats_analysis.py, which must list every model
in SIZES) and <run>/v1_K2/behavior.csv. Prints a markdown table (Chinese row labels, as in stats_tables.md).
usage: python family_compare.py <results dir> <stats dir> NAME=SUBDIR [NAME=SUBDIR ...]
       e.g. python family_compare.py results stats 7B=srvA_1108/Qwen2.5-7B 14B=srvA_1108/Qwen2.5-14B Llama-8B=srvA_1108/Meta-Llama-3.1-8B
"""
import json
import os
import sys

import pandas as pd

root, sdir = sys.argv[1], sys.argv[2]
models = [a.split("=", 1) for a in sys.argv[3:]]
J = json.load(open(os.path.join(sdir, "stats.json")))
pct = lambda x: f"{100 * x:.0f}%"
ci = lambda t: f"{100 * t[0]:.0f}% [{100 * t[1]:.0f}, {100 * t[2]:.0f}]"
dpp = lambda t: f"{100 * t[0]:+.0f} [{100 * t[1]:+.0f}, {100 * t[2]:+.0f}]"


def p(x):
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


rows = []


def add(label, fn):
    cells = []
    for name, sub in models:
        try:
            cells.append(fn(name, sub))
        except (KeyError, FileNotFoundError, IndexError) as e:
            cells.append(f"—（{type(e).__name__}）")
    rows.append(f"| {label} | " + " | ".join(cells) + " |")


def beh(rule):
    def f(name, sub):
        b = pd.read_csv(os.path.join(root, sub, "v1_K2", "behavior.csv")).set_index("rule")
        return f"{pct(b.loc[rule, 'full'])} / {pct(b.loc[rule, 'corrupted'])} / {pct(b.loc[rule, 'zero'])}"
    return f


for r in ("constant", "progression", "distribute_three", "arithmetic", "copy"):
    add(f"行为：{r} 完整 / 打乱 / 零样本（原测试集 200 题）", beh(r))


def held(rule, key):
    def f(name, sub):
        e = J["heldout"][name]["v1"][rule]
        if key == "own_best":
            return f"{pct(e['own'][0])} / {pct(e['best'][0])}（{e['best_other'].replace('fv:', '').replace('ctrl:', '')}）"
        if key == "diff":
            return f"{dpp(e['acc_vs_best'])}，p {p(e['acc_vs_best_holm'])}"
        if key == "lgt":
            t = e["lgt_vs_best"]
            return f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]，p {p(e['lgt_vs_best_holm'])}"
        if key == "n":
            return f"{e['n']}"
    return f


for r in ("distribute_three", "constant", "progression"):
    add(f"留出 F1 {r}：n", held(r, "n"))
    add(f"留出 F1 {r}：自己 / 其他最高", held(r, "own_best"))
    add(f"留出 F1 {r}：差（百分点）[95%]，Holm p", held(r, "diff"))
    add(f"留出 F1 {r}：logit 差 [95%]，Holm p", held(r, "lgt"))


def v2(key):
    def f(name, sub):
        e = J["heldout"][name]["v2"]
        if key == "own":
            return f"{pct(e['own'])} / {pct(e['pooled'])}；{dpp(e['acc_own_vs_pooled'])}，p {p(e['acc_own_vs_pooled_holm'])}"
        return f"{pct(e['same'])} / {pct(e['diff'])}；{dpp(e['acc_same_vs_diff'])}，p {p(e['acc_same_vs_diff_holm'])}"
    return f


add("留出 F2 按 d / 混合 d 的 v_prog（α=3）；差，Holm p", v2("own"))
add("留出 F2 v_prog,d → +k：k 相同 / 不同；差，Holm p", v2("same"))


def tr(lab, side):
    def f(name, sub):
        e = J[f"transplant_{name}"][lab]
        return ci(e[side]) + (f"，p {p(e['p_holm'])}" if side == "b" else "")
    return f


add("移植：置灰 +prog α=3 答 prog", tr("greyed prog vs random", "a"))
add("移植：置灰 随机方向 α=3 答 prog，p", tr("greyed prog vs random", "b"))
add("移植：置灰 +dist3 α=2 答 dist3", tr("greyed dist3 vs random", "a"))
add("移植：置灰 随机方向 α=2 答 dist3，p", tr("greyed dist3 vs random", "b"))
add("移植：完整 K=2 头内容替换 α=2", tr("K2 swap vs swap_const", "a"))
add("对照：同组头换成 constant 的均值 α=2，p", tr("K2 swap vs swap_const", "b"))
add("对照：随机头换成 progression 的均值 α=2，p", tr("K2 swap vs swap_rand", "b"))
add("移植：完整 K=2 头内容替换 α=0.5（p：α=2 对 α=0.5）", tr("K2 swap a=2 vs a=0.5", "b"))
add("Rule-VoE（α=2）：干预前 / 后 a+3d 更意外", lambda n, s: f"{ci(J[f'voe_{n}']['before'])} → {ci(J[f'voe_{n}']['after'])}，p {p(J[f'voe_{n}']['p'])}")
for r in ("constant", "progression", "distribute_three", "copy"):
    add(f"汇总层（最后 token 恢复率过 0.5）：{r}",
        lambda n, s, r=r: f"{J[f'crossing_{n}_{r}']['layer']} [{J[f'crossing_{n}_{r}']['ci'][0]:.0f}, {J[f'crossing_{n}_{r}']['ci'][1]:.0f}] / {J[f'crossing_{n}_{r}']['L']}"
                          f"（{J[f'crossing_{n}_{r}']['layer'] / J[f'crossing_{n}_{r}']['L']:.2f}）")

print("| 指标 | " + " | ".join(n for n, _ in models) + " |")
print("|---|" + "---|" * len(models))
print("\n".join(rows))
