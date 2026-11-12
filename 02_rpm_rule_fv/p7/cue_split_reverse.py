"""P7 cue_split_reverse (11/11): the cue-row split of reverse_transfer.py (stats/p7/reverse_transfer.md): the +k task
vectors plus:k injected into held-out progression items (reverse), next to F2's direction prog:d -> +k items (forward).
No model, no GPU.
  python -I -B p7/cue_split_reverse.py              (run in 02_rpm_rule_fv/; numpy, pandas, scipy)
  python -I -B p7/cue_split_reverse.py --md-only    rewrites cue_split_reverse.md from cue_split_reverse.json
Writes stats/p7/cue_split_reverse.{md,json}. Nothing that already exists is changed.

Items and flags
  The test items are stats_eval.py's held-out v2 items (results/srvA_1108/<model>/stats_eval/items.csv.gz), the same
  items as F2. Their cue flags are already in stats/p7/cue_flags.csv (four Qwen2.5 sizes; replayed from the seeds and
  checked item by item against the saved data by cue_flags.py) and, for Llama-3.1-8B, in cue_flags_llama.csv
  (cue_split_llama.py, same replay and checks). Here every item key, matrix, answer and full_correct of items.csv.gz is
  matched against the flags again (STOP on any difference). Progression items: has_cue_row (a context row of the
  corrupted prompt starts with the query row's (q0, q1)). +k items: has_cue_x (a demonstration with x = q), which never
  occurs, so the forward direction has no cue subset and "no cue" = all items.
Definitions as reverse_transfer.py (items the model solves in full context; correct = top-1 is the answer digit;
margin = log P(answer) - max log P(other digit), nats). Per item of target step t:
  own = the target task's own vector, matched = the other task's vector of the same step, other = the mean over the
  other task's three remaining vectors (correct and margin averaged per item).
Tests as reverse_transfer.py and cue_split.py: exact sign test of per-item accuracy differences, Wilcoxon signed-rank of
margin differences, bootstrap 95% intervals over items (2000 resamples; seed 0 for every comparison as in cue_split.py -
reverse_transfer.py ran one generator through everything, so its intervals differ in the draws only).
Holm: within each model and subset over reverse_transfer.py's family of 24 tests = {reverse |d|=1, forward |k|=1,
forward |k|=2} x {matched - other, matched - own} x {accuracy, margin} x {alpha 3, alpha 1}. The no-cue subset has all
24 (the forward tests are the all-item tests); the cue subset has only the 8 reverse tests.
Cue vs no-cue (two independent item sets): difference of means, bootstrap interval resampling each set, two-sided
permutation p (10000 relabellings), uncorrected - cue_split.perm_diff.
Self-check (STOP on any difference): on all items every point estimate, unadjusted p and Holm p of
reverse_transfer.json's 24 tests per Qwen size, the group sizes and the asymmetry point estimates are reproduced; the
largest difference of an interval end point is reported. Llama-3.1-8B is not in reverse_transfer.json; its all-item
forward numbers are checked against stats.json F2 instead (k same / k different accuracy, difference, unadjusted p).
Original test split (reverse_transfer.md table 4, results/<size>/v2_prog_succ/cross.csv): summaries only, no per-item
file, so it cannot be split. What can be said without a model: prog_succ.py's test prompts are replayed from seed 1
(cue_flags.rebuild_v2's draws, extended to keep the test prompts; its train / valid sets and the first test prompt of
every d must equal the rebuild and every model's config.json) and the share of test prompts with a cue row is counted
per d. cross.csv only used the test items the model solved in full context (n <= 120 per d), so the count among the
items actually used is bounded, not known.
"""
import json
import os
import random
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import cue_split as CS  # noqa: E402
import cue_split_llama as CL  # noqa: E402

RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "stats", "p7")
SRVA = os.path.join(RES, "srvA_1108")
QW = ["3B", "7B", "14B", "32B"]
LL = "Llama-8B"
DIRS = {**{s: os.path.join(SRVA, f"Qwen2.5-{s}") for s in QW}, LL: os.path.join(SRVA, "Meta-Llama-3.1-8B")}
ORIG = {"3B": ".", "7B": "Qwen2.5-7B", "14B": "Qwen2.5-14B", "32B": "Qwen2.5-32B", LL: os.path.join("srvA_1108", "Meta-Llama-3.1-8B")}
DS_ = CS.DS_
GROUPS = [("rev_d1", "rev", ["-1", "+1"]), ("fwd_k1", "fwd", ["-1", "+1"]), ("fwd_k2", "fwd", ["-2", "+2"])]
ALPHAS = ["3", "1"]
TESTS = [("acc_matched_vs_other", "c_matched", "c_other", "acc"), ("lgt_matched_vs_other", "m_matched", "m_other", "lgt"),
         ("acc_matched_vs_own", "c_matched", "c_own", "acc"), ("lgt_matched_vs_own", "m_matched", "m_own", "lgt")]
TN = {"acc_matched_vs_other": "对上 − 其他三个，准确率", "lgt_matched_vs_other": "对上 − 其他三个，logit 差",
      "acc_matched_vs_own": "对上 − 自己，准确率", "lgt_matched_vs_own": "对上 − 自己，logit 差"}
SUBS, SN = CS.SUBS, CS.SN
log = CS.log


def arms(df, s, direction, t, alpha, FLAG):
    """per held-out item of target step t: correct (c_), margin (m_), top-1 digit (t_) under none / own / matched / the
    three others, and the item's flag entry"""
    np, pd = CS.np, CS.pd
    tgt, src = (f"prog:{t}", "plus:") if direction == "rev" else (f"plus:{t}", "prog:")
    oth = [src + j for j in DS_ if j != t]
    C, M, T = CS.item_table(df, "v2", tgt, float(alpha))
    info = [FLAG[(s, "v2", tgt, int(i))] for i in C.index]
    f = pd.DataFrame({"t": t, "cue": [x["cue"] for x in info]}, index=C.index)
    for k, c in (("none", "none"), ("own", tgt), ("matched", src + t)):
        f["c_" + k], f["m_" + k], f["t_" + k] = C[c].astype(float), M[c], T[c]
    f["c_other"], f["m_other"] = C[oth].mean(axis=1), M[oth].mean(axis=1)
    for j, c in enumerate(oth):
        f[f"t_other{j}"] = T[c]
    return f, info


def group(df, s, direction, ts, alpha, FLAG):
    fs, info = [], []
    for t in ts:
        f, i = arms(df, s, direction, t, alpha, FLAG)
        fs.append(f)
        info += i
    return CS.pd.concat(fs).reset_index(drop=True), info


def describe(f):
    n = len(f)
    e = {"n": n, "n_by_step": {t: int((f.t == t).sum()) for t in DS_ if (f.t == t).any()}}
    for k in ("none", "own", "matched"):
        e[k] = [int(f["c_" + k].sum()), n]
    e["other"] = float(f.c_other.mean())
    e["margin_mean"] = {k: float(f["m_" + k].mean()) for k in ("none", "own", "matched", "other")}
    return e


def tested(f):
    if not len(f):
        return None
    e = describe(f)
    e["matched_nondigit"] = int((f.t_matched == -1).sum())      # items whose top-1 token under the matched vector is no digit
    for nm, a, b, kind in TESTS:
        e[nm] = (CS.pair_acc if kind == "acc" else CS.pair_margin)(f[a].to_numpy(), f[b].to_numpy())
    return e


def eff(f, nm):
    a, b = next((a, b) for n_, a, b, _ in TESTS if n_ == nm)
    return (f[a] - f[b]).to_numpy(float)


def orig_test_cues(F):
    """prog_succ.py's seed-1 data as cue_flags.rebuild_v2 draws it, keeping the test prompts: per d the number of test
    prompts (corrupted prompt exists) and how many have a cue row"""
    G, K = F.G, F.K
    rng = random.Random(1)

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

    used, first, out = {}, {}, {}
    for d in F.DS:
        q, sh, n, ncue, nnone = set(), set(), 0, 0, 0
        for split, m in (("train", 120), ("valid", 80), ("test", 120)):
            for i in range(m):
                it = prog_item(d)
                shots = [prog_matrix(d) for _ in range(K)]
                pr = [G.build_prompt(dict(it, d=d), shots, v, rng) for v in ("full", "corrupted", "zero")]
                if split == "test":
                    if i == 0:
                        first[f"prog:{d:+d}"] = pr
                    if pr[1] is None:
                        nnone += 1
                        continue
                    fl = F.matrix_item_flags(pr[0], pr[1], it["matrix"], shots, "progression", f"orig test prog:{d:+d} item {i}")
                    n += 1
                    ncue += fl["has_cue_row"]
                else:
                    q.add(F.key(it["matrix"]))
                    sh.update(F.key(x) for x in shots)
        used[d] = (q, sh)
        out[f"{d:+d}"] = {"n_test": n, "n_cue": int(ncue), "n_no_corrupted": nnone}
    used0, first0 = F.rebuild_v2()
    if used != used0 or first != first0:
        raise SystemExit("STOP: the replay of prog_succ.py's test split differs from cue_flags.rebuild_v2")
    return out, first


def compute():
    CS.load_libs()
    np, pd = CS.np, CS.pd
    FLAG, nq = CS.read_flags(os.path.join(OUT, "cue_flags.csv"))
    models, checks = list(QW), []
    pl = os.path.join(OUT, "cue_flags_llama.csv")
    if os.path.exists(pl):
        fl, nl = CS.read_flags(pl)
        FLAG.update(fl)
        models.append(LL)
        checks.append(f"`cue_flags.csv`（{nq} 行）和 `cue_flags_llama.csv`（{nl} 行）：每行的线索标记都能从 context_intact / labels_corrupted 两列重算出来，全部一致")
    else:
        checks.append(f"`cue_flags.csv`（{nq} 行）：每行的线索标记都能从 context_intact / labels_corrupted 两列重算出来，全部一致（没有 `cue_flags_llama.csv`，不含 Llama）")
    PUB = json.load(open(os.path.join(OUT, "reverse_transfer.json")))["models"]
    SJ = json.load(open(os.path.join(ROOT, "stats", "stats.json")))["heldout"]
    R = {"models": {}, "order": models}
    cid = {"acc": 0.0, "lgt": 0.0}
    close = lambda x, y: bool(np.isclose(x, y, rtol=1e-9, atol=1e-12))
    for s in models:
        df = CL.load_items_dir(DIRS[s])
        df = df[df.task == "v2"].reset_index(drop=True)
        g = df.groupby(["target", "item"]).agg(matrix=("matrix", "first"), answer=("answer", "first"), fc=("full_correct", "first"))
        keys = {(s, "v2", t_, int(i)) for t_, i in g.index}
        have = {k_ for k_ in FLAG if k_[0] == s and k_[1] == "v2"}
        bad = [k_ for k_, r_ in zip(g.index, g.itertuples(index=False))
               if FLAG[(s, "v2", k_[0], int(k_[1]))]["matrix"] != r_.matrix or FLAG[(s, "v2", k_[0], int(k_[1]))]["answer"] != int(r_.answer)
               or FLAG[(s, "v2", k_[0], int(k_[1]))]["full_correct"] != str(bool(r_.fc))] if keys == have else ["keys"]
        if bad:
            raise SystemExit(f"STOP: {s}: v2 items of items.csv.gz and the cue flags differ: {bad[:3]}")
        checks.append(f"{s}：`items.csv.gz` 的 v2 题（{len(keys)} 道，prog:d 和 plus:k）和线索标记的题号集合、矩阵、答案、full_correct 逐题一致")
        M = {}
        for a in ALPHAS:
            A = {}
            G_ = {}
            for gname, direction, ts in GROUPS:
                f, info = group(df, s, direction, ts, a, FLAG)
                G_[gname] = (f, info)
                cue = f.cue.to_numpy(bool)
                e = {"n_cue": int(cue.sum()), "sub": {sub: tested(f[msk]) for sub, msk in CS.masks(cue).items()}}
                if gname == "rev_d1":
                    e["diff"] = {k: CS.perm_diff(f[c].to_numpy(float)[cue], f[c].to_numpy(float)[~cue])
                                 for k, c in (("none", "c_none"), ("own", "c_own"), ("matched", "c_matched"), ("other", "c_other"))}
                    for nm, *_ in TESTS:
                        x = eff(f, nm)
                        e["diff"][nm] = CS.perm_diff(x[cue], x[~cue])
                    tops = {k: f["t_" + k].to_numpy() for k in ("none", "own", "matched", "other0", "other1", "other2")}
                    cp = CS.copy_stats(info, cue, tops)
                    o = [cp.pop(f"other{j}") for j in range(3)]
                    cp["other"] = {"copy": [sum(x["copy"][0] for x in o), sum(x["copy"][1] for x in o)],
                                   "correct": [sum(x["correct"][0] for x in o), sum(x["correct"][1] for x in o)],
                                   "base": float(np.mean([x["base"] for x in o])) if all(x["base"] is not None for x in o) else None}
                    e["copy"] = cp
                    e["by_d"] = {t: {sub: tested(f[(f.t == t).to_numpy() & msk]) for sub, msk in CS.masks(cue).items()} for t in ts}
                A[gname] = e
            # asymmetry at |step| = 1: forward (all items, no cue item exists) minus reverse (subset), independent item sets
            fw, rv = G_["fwd_k1"][0], G_["rev_d1"][0]
            rc = rv.cue.to_numpy(bool)
            A["asym_d1"] = {nm: {sub: CS.perm_diff(eff(fw, nm), eff(rv, nm)[msk]) for sub, msk in CS.masks(rc).items()}
                            for nm in ("acc_matched_vs_own", "acc_matched_vs_other", "lgt_matched_vs_own")}
            # the held-out d = +-2 progression items (4 per model): cue flags only
            d2 = [arms(df, s, "rev", t, a, FLAG)[0] for t in ("-2", "+2")]
            A["rev_d2"] = {t: {"n": len(f), "n_cue": int(f.cue.sum())} for t, f in zip(("-2", "+2"), d2)}
            M[a] = A
        # Holm within the model and subset over the family of 24 tests (those that exist in the subset)
        for sub in SUBS:
            fam = [M[a][gname]["sub"][sub][nm] for a in ALPHAS for gname, *_ in GROUPS if M[a][gname]["sub"][sub] for nm, *_ in TESTS]
            for x, q in zip(fam, CS.holm([x["p"] for x in fam])):
                x["p_holm"], x["holm_family"] = q, len(fam)
        # self-check on all items
        if s in PUB:
            for a in ALPHAS:
                ref = PUB[s][f"alpha={a}"]
                for gname, *_ in GROUPS:
                    mine, th = M[a][gname]["sub"]["all"], ref[gname]
                    ok = mine["n"] == th["n"] and mine["n_by_step"] == th["n_by_step"] and close(mine["other"], th["other"][0]) and \
                        all(close(mine[k][0] / mine[k][1], th[k][0]) for k in ("none", "own", "matched"))
                    for nm, _, _, kind in TESTS:
                        ok &= close(mine[nm]["m"], th[nm][0]) and close(mine[nm]["p"], th[nm][3]) and close(mine[nm]["p_holm"], th[nm + "_holm"])
                        cid[kind] = max(cid[kind], abs(mine[nm]["lo"] - th[nm][1]), abs(mine[nm]["hi"] - th[nm][2]))
                    if not ok:
                        raise SystemExit(f"STOP: {s} alpha {a} {gname}: all-item recomputation differs from reverse_transfer.json")
                for nm, v in ref["asym_d1"].items():
                    if not close(M[a]["asym_d1"][nm]["all"]["m"], v[0]):
                        raise SystemExit(f"STOP: {s} alpha {a} asymmetry {nm} differs from reverse_transfer.json")
                if {t: M[a]["rev_d2"][t]["n"] for t in ("-2", "+2")} != {t: ref["rev_d2_counts"][t]["n"] for t in ("-2", "+2")}:
                    raise SystemExit(f"STOP: {s}: d = +-2 item counts differ")
            checks.append(f"{s}：全部题上重算的 24 个检验（反向 d=±1、正向 k=±1、正向 k=±2 × 4 个比较 × α=3、1）和 `reverse_transfer.json` 一致："
                          f"题数、四个条件的准确率、点估计、原始 p、Holm p；表 3 的三个“正向 − 反向”点估计也一致")
        else:
            f2 = SJ[s]["v2"]
            fall, _ = group(df, s, "fwd", DS_, "3", FLAG)
            dlt = (fall.c_matched - fall.c_other).to_numpy()
            ok = close(fall.c_matched.mean(), f2["same"]) and close(fall.c_other.mean(), f2["diff"]) and close(dlt.mean(), f2["acc_same_vs_diff"][0]) \
                and close(CS.pair_acc(fall.c_matched, fall.c_other)["p"], f2["acc_same_vs_diff"][3]) \
                and close(CS.pair_margin(fall.m_matched, fall.m_other)["m"], f2["lgt_same_vs_diff"][0]) \
                and {t: int((fall.t == t).sum()) for t in DS_} == {t: int(f2["n_plus_by_k"][t]) for t in DS_}
            if not ok:
                raise SystemExit(f"STOP: {s}: F2 of stats.json not reproduced")
            checks.append(f"{s}：不在 `reverse_transfer.json` 里；用同一段代码在全部题上复算出了 `stats.json` 的 F2（正向 4 个 k 合并：每个 k 的题数、"
                          f"k 相同 / 不同的准确率、两个差值、准确率差的原始 p）")
        R["models"][s] = M
        log(f"{s} done")
    checks.append(f"全部题上的 bootstrap 区间和 `reverse_transfer.json` 比（四个 Qwen 规模，96 个检验），端点最多差 {100 * cid['acc']:.1f} 个百分点（准确率）、"
                  f"{cid['lgt']:.3f} nats（logit 差），来自重抽样的随机数不同")
    R["ci_max_diff"] = cid
    # original test split: cue share of the replayed test prompts, and how many items cross.csv used
    CL.load_flag_defs()
    F = CL.F
    oc, first = orig_test_cues(F)
    used = {}
    for s in models:
        d1 = DIRS[s]
        c2 = json.load(open(os.path.join(d1, "v2_prog_succ", "config.json")))
        if not all(first[t] == [c2["example"][t][v] for v in ("full", "corrupted", "zero")] for t in first):
            raise SystemExit(f"STOP: {s}: replayed first test prompts differ from v2_prog_succ/config.json")
        c = pd.read_csv(os.path.join(RES, ORIG[s], "v2_prog_succ", "cross.csv"))
        used[s] = {t: int(c[(c.vector == "none") & (c.target == f"prog:{t}") & (c.alpha == 3.0)].n.iloc[0]) for t in DS_}
    checks.append("原测试集：按 seed 1 重放 `prog_succ.py` 的出题，train / valid 用过的矩阵集合和 `cue_flags.py` 的 rebuild_v2 相同；"
                  f"每个 d 第一道测试题的三个提示和 {len(models)} 个模型各自的 `v2_prog_succ/config.json` 逐字相同（测试题只有每个 d 的第一道存了提示，"
                  "其余 119 道没法逐题核对，只能靠同一串随机数保证）；每道测试题的完整版和打乱版提示都通过了 `cue_flags.py` 的结构检查")
    R["orig_split"] = {"replay": oc, "n_used": used}
    R["checks"] = checks
    R["settings"] = {"bootstrap": CS.B, "permutations": CS.NPERM}
    return CS.clean(R)


# ---------------------------------------------------------------- markdown
fd, fp, hp, rp, acc, pc = CS.fd, CS.fp, CS.hp, CS.rp, CS.acc, CS.pc


def summary_lines(R):
    """要点. Every number comes from R; the qualitative statements are checked against the numbers first (STOP if they no
    longer hold, so the text cannot drift from the tables)."""
    MM = R["models"]
    Q = [s for s in R["order"] if s != LL]
    mi = lambda x: x.replace("-", "−")
    fdm = lambda t, u=True: mi(fd(t, u))
    ph = lambda t: t["p_holm"]
    pe = lambda p: "p < 0.001" if p < 1e-3 else f"p = {p:.3f}"
    sl = lambda xs: " / ".join(xs)
    rv = lambda s, a, sub: MM[s][a]["rev_d1"]["sub"][sub]
    t_ = lambda s, a, sub, nm: rv(s, a, sub)[nm]
    kn = lambda v: f"{v[0]}/{v[1]}"
    pc0 = lambda v: f"{100 * v[0] / v[1]:.0f}%"

    def pp(x):
        v = f"{100 * x:+.0f}"
        return "0" if v in ("+0", "-0") else mi(v)

    def need(c, what):
        if not c:
            raise SystemExit(f"STOP: the summary text no longer matches the numbers ({what}); rewrite summary_lines")

    MO, MW = ("acc_matched_vs_other", "lgt_matched_vs_other"), ("acc_matched_vs_own", "lgt_matched_vs_own")
    need(Q == QW, "the four Qwen sizes")
    need(all(ph(t_(s, a, sub, nm)) < 1e-3 for s in Q for a in ALPHAS for sub in ("all", "nocue") for nm in MO), "matched - other, Qwen")
    need(all(t_(s, a, "nocue", MO[1])["m"] >= t_(s, a, "all", MO[1])["m"] for s in Q for a in ALPHAS), "matched - other margin does not shrink")
    small = [(s, a) for s in Q for a in ALPHAS if t_(s, a, "nocue", MO[0])["m"] < t_(s, a, "all", MO[0])["m"]]
    need(small == [("14B", "3")] and pp(t_("14B", "3", "nocue", MO[0])["m"] - t_("14B", "3", "all", MO[0])["m"]) == "−2", f"matched - other accuracy {small}")
    chg = sorted((s, a, nm) for s in R["order"] for a in ALPHAS for nm in MO + MW
                 if (ph(t_(s, a, "all", nm)) < .05) != (ph(t_(s, a, "nocue", nm)) < .05))
    need(chg == sorted([("7B", "3", MW[0]), ("32B", "3", MW[0]), ("32B", "1", MW[0]), ("14B", "3", MW[1])]), f"significance changes {chg}")
    need(all(ph(t_(s, "3", "nocue", MW[1])) < 1e-3 and t_(s, "3", "nocue", MW[1])["m"] < 0 for s in ("7B", "32B")), "7B / 32B margin gap stays")
    fchg = sorted((s, a, g, nm) for s in R["order"] for a in ALPHAS for g in ("fwd_k1", "fwd_k2") for nm in MO + MW
                  if (ph(MM[s][a][g]["sub"]["all"][nm]) < .05) != (ph(MM[s][a][g]["sub"]["nocue"][nm]) < .05))
    need(fchg == [("32B", "1", "fwd_k1", MW[0])], f"forward Holm changes {fchg}")
    fx = MM["32B"]["1"]["fwd_k1"]["sub"]
    need(fx["all"][MW[0]]["p"] == fx["nocue"][MW[0]]["p"], "forward raw p unchanged")
    asy = lambda s, a, sub, nm="acc_matched_vs_own": MM[s][a]["asym_d1"][nm][sub]
    inc0 = lambda t: t["lo"] <= 0 <= t["hi"]
    need([s for s in Q if not inc0(asy(s, "3", "all"))] == ["3B", "7B", "32B"] and all(inc0(asy(s, "3", "nocue")) for s in Q), "asymmetry alpha 3")
    need(not inc0(asy("14B", "1", "all")) and not inc0(asy("14B", "1", "nocue")), "14B alpha 1 asymmetry")
    need(all(not inc0(asy(s, "3", "nocue", "lgt_matched_vs_own")) for s in Q), "margin asymmetry stays")
    cp = lambda s, a, k: MM[s][a]["rev_d1"]["copy"][k]
    span = lambda xs: f"{min(xs):.0f}–{max(xs):.0f}%"
    O = R["orig_split"]["replay"]
    L = ["## 要点\n"]
    L.append(f"1. **反向迁移按步长特异，这一条不受线索行影响。**Qwen 四个规模的留出 progression 题（d=±1）里带线索行的有 "
             f"{sl([str(rv(s, '3', 'cue')['n']) for s in Q])} 题（{span([100 * rv(s, '3', 'cue')['n'] / rv(s, '3', 'all')['n'] for s in Q])}），"
             f"无线索行的只剩 {sl([str(rv(s, '3', 'nocue')['n']) for s in Q])} 题。无线索行的题上，对上的 plus:k=d 减其他三个 plus:k："
             f"α=3 准确率差 {sl([pp(t_(s, '3', 'nocue', MO[0])['m']) for s in Q])}（全部题 {sl([pp(t_(s, '3', 'all', MO[0])['m']) for s in Q])}），"
             f"α=1 {sl([pp(t_(s, '1', 'nocue', MO[0])['m']) for s in Q])}（全部题 {sl([pp(t_(s, '1', 'all', MO[0])['m']) for s in Q])}）；"
             f"准确率差和 logit 差、两个 α、四个规模 Holm 校正后都是 p < 0.001。去掉线索行以后这个差大多变大（准确率差只有 14B、α=3 小了 2 个百分点；logit 差 4 个规模 × 2 个 α 共 8 格没有一格变小），"
             f"因为线索行压低的是对上的向量：α=3 时它在有线索行的题上答对 {sl([pc0(rv(s, '3', 'cue')['matched']) for s in Q])}，"
             f"无线索行 {sl([pc0(rv(s, '3', 'nocue')['matched']) for s in Q])}。")
    L.append(f"2. **“plus:k=d 比 progression 自己的 prog:d 差多少”要改写。**按 Holm 校正后的 p，四格从显著变成不显著：")
    L.append(f"   - 7B，α=3，准确率：全部题 {fdm(t_('7B', '3', 'all', MW[0]))}（p < 0.001），无线索行 {fdm(t_('7B', '3', 'nocue', MW[0]))}，"
             f"{pe(ph(t_('7B', '3', 'nocue', MW[0])))}（对上 {kn(rv('7B', '3', 'nocue')['matched'])}，自己 {kn(rv('7B', '3', 'nocue')['own'])}，都到顶）；"
             f"有线索行的题上是 {fdm(t_('7B', '3', 'cue', MW[0]))}，有 − 无 {fdm(MM['7B']['3']['rev_d1']['diff'][MW[0]])}（置换 p = {fp(MM['7B']['3']['rev_d1']['diff'][MW[0]]['p'])}）。")
    L.append(f"   - 32B，α=3，准确率：{fdm(t_('32B', '3', 'all', MW[0]))}（p < 0.001）→ {fdm(t_('32B', '3', 'nocue', MW[0]))}，{pe(ph(t_('32B', '3', 'nocue', MW[0])))}"
             f"（对上 {kn(rv('32B', '3', 'nocue')['matched'])}，自己 {kn(rv('32B', '3', 'nocue')['own'])}）；有 − 无 "
             f"{fdm(MM['32B']['3']['rev_d1']['diff'][MW[0]])}（置换 p = {fp(MM['32B']['3']['rev_d1']['diff'][MW[0]]['p'])}，两组之间的差不显著）。")
    L.append(f"   - 32B，α=1，准确率：{fdm(t_('32B', '1', 'all', MW[0]))}（{pe(ph(t_('32B', '1', 'all', MW[0])))}）→ {fdm(t_('32B', '1', 'nocue', MW[0]))}，"
             f"{pe(ph(t_('32B', '1', 'nocue', MW[0])))}；点估计没变，是题数从 {rv('32B', '1', 'all')['n']} 掉到 {rv('32B', '1', 'nocue')['n']} 以后区间变宽。")
    L.append(f"   - 14B，α=3，logit 差（原来是反向的 plus:k=d 比 prog:d 还高）：{fdm(t_('14B', '3', 'all', MW[1]), False)}（p < 0.001）→ "
             f"{fdm(t_('14B', '3', 'nocue', MW[1]), False)}，{pe(ph(t_('14B', '3', 'nocue', MW[1])))}。")
    L.append(f"   7B、32B 的 logit 差在无线索行的题上仍然显著为负（α=3：{fdm(t_('7B', '3', 'nocue', MW[1]), False)}、{fdm(t_('32B', '3', 'nocue', MW[1]), False)} nats，"
             f"Holm p < 0.001），所以“7B、32B 上反向迁移不如自己的向量”按 logit 差还成立，按准确率在无线索行的题上是低 "
             f"{abs(100 * t_('7B', '3', 'nocue', MW[0])['m']):.0f} 和 {abs(100 * t_('32B', '3', 'nocue', MW[0])['m']):.0f} 个百分点，不是全部题上的 "
             f"{abs(100 * t_('7B', '3', 'all', MW[0])['m']):.0f} 和 {abs(100 * t_('32B', '3', 'all', MW[0])['m']):.0f}。"
             f"3B、14B 的准确率差原来就不显著，去掉线索行后是 {fdm(t_('3B', '3', 'nocue', MW[0]))}、{fdm(t_('14B', '3', 'nocue', MW[0]))}。")
    L.append(f"3. **d=±1 上“正向比反向更完整”的准确率不对称，在无线索行的题上看不到了。**`reverse_transfer.md` 表 3 的“对上 − 自己，正向 − 反向”α=3 时是 "
             f"{sl([fdm(asy(s, '3', 'all')) for s in Q])}（3B、7B、32B 区间不含 0）；反向只用无线索行的题以后是 {sl([fdm(asy(s, '3', 'nocue')) for s in Q])}，"
             f"四个规模的区间都含 0（3B 的下端正好是 0）。正向的 +k 题没有线索行，所以原来的不对称有一部分是反向那批题带线索行造成的。"
             f"按 logit 差，无线索行的题上 3B、7B、32B 仍是正向更完整（{sl([fdm(asy(s, '3', 'nocue', 'lgt_matched_vs_own'), False) for s in ('3B', '7B', '32B')])}），"
             f"14B 仍是反向更完整（{fdm(asy('14B', '3', 'nocue', 'lgt_matched_vs_own'), False)}；α=1 的准确率 {fdm(asy('14B', '1', 'nocue'))}，原来 {fdm(asy('14B', '1', 'all'))}）。")
    L.append(f"4. **照抄线索格。**有线索行的题不注入时 top-1 就是线索格里那个错数字的占 {sl([pc0(cp(s, '3', 'none')['copy']) for s in Q])}"
             f"（同一道题别的行 {span([100 * cp(s, '3', 'none')['base'] for s in Q])}）；α=3 注入对上的 plus:k=d 以后降到 {sl([pc0(cp(s, '3', 'matched')['copy']) for s in Q])}，"
             f"注入自己的 prog:d 是 {sl([pc0(cp(s, '3', 'own')['copy']) for s in Q])}，注入其他三个 plus:k 是 {sl([pc0(cp(s, '3', 'other')['copy']) for s in Q])}。")
    L.append(f"5. **正向（prog:d → +k 题）不受影响**：+k 题没有线索行，点估计、区间、原始 p 都是原来的数。Holm p 在无线索行的子集里和反向的检验一起重新校正后，只有一格跨过 0.05："
             f"32B、α=1、k=±1 的“对上 − 自己”准确率差，{fp(ph(fx['all'][MW[0]]))} → {fp(ph(fx['nocue'][MW[0]]))}，原始 p 没变（{fp(fx['all'][MW[0]]['p'])}），只是同组里别的 p 变了。")
    L.append(f"6. **d=±2 的不对称（`reverse_transfer.md` 要点 4）没法按线索行拆。**留出题里 d=±2 每个模型只有 4 题；原测试集的 `cross.csv` 只有汇总数、没有逐题结果。"
             f"按种子重放原测试集的出题，d=−2 / −1 / +1 / +2 各 120 道测试题里带线索行的是 {sl([str(O[t]['n_cue']) for t in DS_])} 道"
             f"（{sl([f'{100 * O[t]["n_cue"] / O[t]["n_test"]:.0f}%' for t in DS_])}），d=±2 的题八成以上带线索行。"
             f"所以表 4 里 d=±2 的反向数字有多少来自线索行，现有数据答不了（见第 5 节）。")
    if LL in MM:
        l3, l1 = (lambda sub, a=a: rv(LL, a, sub) for a in ("3", "1"))
        by = MM[LL]["3"]["rev_d1"]["by_d"]["+1"]
        need(by["all"]["matched"][0] == 0 and ph(t_(LL, "1", "nocue", MO[0])) < 1e-3 and ph(t_(LL, "1", "nocue", MW[0])) >= .05
             and ph(t_(LL, "1", "all", MW[0])) >= .05, "Llama")
        L.append(f"7. **Llama-8B（`reverse_transfer.md` 没有，这里第一次算）。**α=1 时和 Qwen 一样：对上 − 其他三个，全部题 {fdm(t_(LL, '1', 'all', MO[0]))}，"
                 f"无线索行（{l1('nocue')['n']} 题）{fdm(t_(LL, '1', 'nocue', MO[0]))}，Holm p < 0.001；对上 − 自己 {fdm(t_(LL, '1', 'all', MW[0]))} → "
                 f"{fdm(t_(LL, '1', 'nocue', MW[0]))}，都不显著。α=3 时 plus:+1 把输出推坏了：d=+1 的 {by['all']['n']} 题里 {by['all']['matched_nondigit']} 题的 top-1 不是数字，"
                 f"答对 {kn(by['all']['matched'])}（有线索行 {kn(by['cue']['matched'])}，无线索行 {kn(by['nocue']['matched'])}），和线索行无关；"
                 f"所以 α=3 的合并数（对上 − 自己 {fdm(t_(LL, '3', 'all', MW[0]))}，无线索行 {fdm(t_(LL, '3', 'nocue', MW[0]))}）主要来自 d=+1 这一半题的输出坏掉；α=1 时同一批 d=+1 的题对上的向量答对 {kn(MM[LL]['1']['rev_d1']['by_d']['+1']['all']['matched'])}。")
    L.append(f"{8 if LL in MM else 7}. n 的提醒：无线索行的子集每个模型只有 48–56 题，按 d 再拆是 20–36 题（第 4 节）；这些格子里对上和自己的向量常常都在 90% 以上，"
             f"准确率差受上限限制，判断“差多少”时要同时看 logit 差。")
    need(all(48 <= rv(s, "3", "nocue")["n"] <= 56 for s in R["order"]), "no-cue n range")
    need(all(20 <= MM[s]["3"]["rev_d1"]["by_d"][t]["nocue"]["n"] <= 36 for s in R["order"] for t in ("-1", "+1")), "by-d n range")
    return L


def write_md(R):
    md = []
    hdr = lambda h: md.extend([h, "|" + "---|" * (h.count("|") - 1)])
    MS, MM = R["order"], R["models"]
    md.append("# 线索行拆分：反向迁移（+k 向量注入 progression 留出题）（P7 cue_split_reverse，11/11）\n")
    md.append("`reverse_transfer.md` 的反向迁移是把 +k 任务的向量 plus:k 注入留出的 progression 题（打乱版提示）。这些题就是 F2 的那批留出题，"
              "打乱版提示里可能有线索行（有一行上下文的前两格和查询行相同，旁边写着一个错答案，模型会照抄，见 `cue_split.md`）。"
              "这里把 `reverse_transfer.md` 的每个主要比较在全部题、有线索行的题、无线索行的题上分别重算，口径和 `cue_split.md` 相同。"
              "每题有没有线索行用现成的 `cue_flags.csv`（Llama 用 `cue_flags_llama.csv`），不需要重放，也不需要模型。"
              "`reverse_transfer.md` 只有 Qwen 四个规模，Llama-8B 是这里顺带加的（它在全部题上的数也是这里第一次算）。\n")
    md.extend(summary_lines(R))
    md.append("")
    md.append("## 1. 反向 d=±1 的四个比较：全部题、无线索行、有线索行\n")
    md.append("对上 = plus:k=d；其他三个 = k≠d 的三个 plus:k 逐题平均；自己 = prog:d。每格是准确率差（百分点）或 logit 差（nats），[ ] 是 bootstrap 95% 区间。"
              "p 是 Holm 校正后的：每个模型每个子集里，`reverse_transfer.md` 表 1、表 2 的 24 个检验一组（无线索行的子集里正向的 16 个检验就是全部题上的那 16 个；"
              "有线索行的子集只有反向的 8 个）。“有 − 无”是两组题的效应差，[ ] 是两组各自重抽的区间，p 是置换检验（10000 次），未校正。\n")
    hdr("| 模型 | α | 比较 | 全部：n | 效应 | p | 无线索行：n | 效应 | p | 无 − 全部 | 有线索行：n | 效应 | p | 有 − 无 | p |")
    for s in MS:
        for a in ALPHAS:
            e = MM[s][a]["rev_d1"]
            for nm, _, _, kind in TESTS:
                u = kind == "acc"
                al, nc, cu = (e["sub"][k] for k in SUBS[:1] + ["nocue", "cue"])
                chg = fd({"m": nc[nm]["m"] - al[nm]["m"]}, u)
                md.append(f"| {s} | {a} | {TN[nm]} | {al['n']} | {fd(al[nm], u)} | {hp(al[nm])} | {nc['n']} | {fd(nc[nm], u)} | {hp(nc[nm])} | {chg} | "
                          f"{cu['n'] if cu else 0} | {fd(cu[nm], u) if cu else '—'} | {hp(cu[nm]) if cu else '—'} | {fd(e['diff'][nm], u)} | {rp(e['diff'][nm])} |")
    md.append("")
    md.append("## 2. 反向 d=±1：各条件的准确率和照抄线索格\n")
    md.append("n 后面括号里是 d = −1 / +1 的题数。“照抄”只在有线索行的题上算：top-1 就是线索格里那个错数字的比例（其他三个 plus:k 合起来算，分母 3n）；"
              "“别的行”是 top-1 等于同一道题另一行上下文第三格的比例（定义同 `cue_split.md` 2.3），不注入时的对照。\n")
    hdr("| 模型 | α | 题 | n（按 d） | 不注入 | 自己 prog:d | 对上 plus:k=d | 其他三个 | 照抄：不注入 | 自己 | 对上 | 其他三个 | 别的行（不注入） |")
    for s in MS:
        for a in ALPHAS:
            e = MM[s][a]["rev_d1"]
            for sub in SUBS:
                x = e["sub"][sub]
                if not x:
                    continue
                c = e["copy"]
                cp = [acc(c[k]["copy"]) for k in ("none", "own", "matched", "other")] + [pc(c["none"]["base"])] if sub == "cue" else ["—"] * 5
                md.append(f"| {s} | {a} | {SN[sub]} | {x['n']}（{' / '.join(str(x['n_by_step'].get(t, 0)) for t in ('-1', '+1'))}） | {acc(x['none'])} | "
                          f"{acc(x['own'])} | {acc(x['matched'])} | {pc(x['other'])} | " + " | ".join(cp) + " |")
    md.append("")
    md.append("### 2.2 有线索行减无线索行（各条件的准确率）\n")
    md.append("两组题的均值差，[ ] 是两组各自重抽的 bootstrap 区间，p 是置换检验，未校正。\n")
    hdr("| 模型 | α | n（有 / 无） | 不注入：有 / 无 | 差 | p | 自己：有 / 无 | 差 | p | 对上：有 / 无 | 差 | p | 其他三个：有 / 无 | 差 | p |")
    for s in MS:
        for a in ALPHAS:
            D = MM[s][a]["rev_d1"]["diff"]
            md.append(f"| {s} | {a} | {D['none']['na']} / {D['none']['nb']} | " + " | ".join(
                f"{pc(D[k]['a'])} / {pc(D[k]['b'])} | {fd(D[k])} | {rp(D[k])}" for k in ("none", "own", "matched", "other")) + " |")
    md.append("")
    md.append("## 3. d=±1 上的不对称（正向 k=±1 减反向 d=±1），反向只用无线索行的题\n")
    md.append("正向的 +k 题没有线索行（见第 5 节），所以正向用全部题，反向分别用全部题和无线索行的题。两个方向是两批独立的题，[ ] 是两批各自 bootstrap 2000 次；"
              "和 `reverse_transfer.md` 表 3 一样不给 p、不做多重校正。正值 = 正向迁移得更完整。\n")
    hdr("| 模型 | α | 反向 n：全部 / 无线索行 | 对上 − 自己，正向 − 反向（百分点）：全部 | 无线索行 | logit 差：全部 | 无线索行 | 对上 − 其他，正向 − 反向（百分点）：全部 | 无线索行 |")
    for s in MS:
        for a in ALPHAS:
            y = MM[s][a]["asym_d1"]
            cell = lambda nm, sub, u=True: fd(y[nm][sub], u)
            md.append(f"| {s} | {a} | {y['acc_matched_vs_own']['all']['nb']} / {y['acc_matched_vs_own']['nocue']['nb']} | "
                      f"{cell('acc_matched_vs_own', 'all')} | {cell('acc_matched_vs_own', 'nocue')} | {cell('lgt_matched_vs_own', 'all', False)} | "
                      f"{cell('lgt_matched_vs_own', 'nocue', False)} | {cell('acc_matched_vs_other', 'all')} | {cell('acc_matched_vs_other', 'nocue')} |")
    md.append("")
    md.append("## 4. 反向按 d 拆开（探索，只有区间）\n")
    md.append("对应 `reverse_transfer.md` 表 5 的前两行。区间是对题目 bootstrap 2000 次，没有 p，没有做多重校正。**n < 20 的格子加了“※”**，只能当参考。"
              "表 5 的“更严子集”（28 题）再按线索行拆每格只剩个位数到十几题，没有拆。\n")
    hdr("| 模型 | α | d | 题 | n | 不注入 | 自己 | 对上 | 其他三个 | 对上 − 其他（百分点） | 对上 − 自己（百分点） | logit 差：对上 − 自己 |")
    ci = lambda t, u=True: fd({k: t[k] for k in ("m", "lo", "hi")}, u)
    for s in MS:
        for a in ALPHAS:
            for t in ("-1", "+1"):
                for sub in SUBS:
                    x = MM[s][a]["rev_d1"]["by_d"][t][sub]
                    if not x:
                        continue
                    md.append(f"| {s} | {a} | {t} | {SN[sub]} | {x['n']}{'※' if x['n'] < 20 else ''} | {acc(x['none'])} | {acc(x['own'])} | {acc(x['matched'])} | "
                              f"{pc(x['other'])} | {ci(x['acc_matched_vs_other'])} | {ci(x['acc_matched_vs_own'])} | {ci(x['lgt_matched_vs_own'], False)} |")
    md.append("")
    md.append("## 5. 正向、d=±2 和原测试集\n")
    npl = {s: sum(MM[s]["3"][g]["sub"]["all"]["n"] for g in ("fwd_k1", "fwd_k2")) for s in MS}
    ncx = {s: sum(MM[s][a][g]["n_cue"] for a in ALPHAS for g in ("fwd_k1", "fwd_k2")) for s in MS}
    md.append(f"- **正向（prog:d → +k 题）不受影响。**+k 题的 q 和 6 个示例的 x 是不放回抽的，没有 x = q 的示例行：" +
              "、".join(f"{s} {npl[s]} 题里 {ncx[s]} 道" for s in MS) +
              "。所以 `reverse_transfer.md` 表 1、表 2 的正向各行在无线索行的子集上就是原来的数（点估计、区间、原始 p 都不变）；"
              "它们的 Holm p 在无线索行的子集里和反向的无线索行检验一起重新校正，数字在 `cue_split_reverse.json`。")
    d2 = {s: MM[s]["3"]["rev_d2"] for s in MS}
    md.append("- **留出题的 d=±2**（每个模型 d=−2 1 题、d=+2 3 题，原文档也只列了题数）：带线索行的题数 " +
              "、".join(f"{s} {d2[s]['-2']['n_cue']}/{d2[s]['-2']['n']} 和 {d2[s]['+2']['n_cue']}/{d2[s]['+2']['n']}" for s in MS) + "。n 太小，没有拆。")
    O = R["orig_split"]
    md.append("- **原测试集（`reverse_transfer.md` 表 4，d=±2 的不对称只能看那里）没法拆。**`cross.csv` 只有每个（向量，目标）的准确率和题数，没有逐题结果。"
              "能做的只有按种子重放原测试集的出题，数每个 d 的 120 道测试题里多少道的打乱版提示带线索行（测试题对所有模型是同一批）：")
    md.append("")
    hdr("| d | 测试题（有打乱版提示的） | 带线索行 | 占比 | " + " | ".join(f"{s}：`cross.csv` 用了几题" for s in MS) + " |")
    for t in DS_:
        o = O["replay"][t]
        md.append(f"| {t} | {o['n_test']} | {o['n_cue']} | {100 * o['n_cue'] / o['n_test']:.0f}% | " + " | ".join(str(O["n_used"][s][t]) for s in MS) + " |")
    md.append("")
    md.append("  `cross.csv` 只用了完整上下文答对的测试题，哪几道被去掉没有存，所以实际用到的题里带线索行的题数只能给范围（最多少掉被去掉的那几道）。"
              "原测试集的 d=±2 题大部分带线索行，表 4 里 d=±2 的反向数字（plus:±2 比 prog:±2 低很多）有多少来自线索行，现有数据答不了；"
              "要答需要在服务器上对 d=±2 的无线索行题重跑 plus:k 注入（`prog_resplit` 的留出题当时没有注入 plus 向量）。")
    md.append("")
    md.append("## 6. 方法和核对\n")
    md.append("- 题、判对、logit 差、四个条件（不注入 / 自己 / 对上 / 其他三个）的定义同 `reverse_transfer.md`。检验：准确率差用精确符号检验，logit 差用 Wilcoxon 符号秩检验，"
              "区间是对题目 bootstrap 2000 次（每个比较固定种子 0，和 `cue_split.py` 一样；`reverse_transfer.py` 是一串随机数用到底，所以全部题上的区间端点和原表有抽样上的小差别）。"
              "统计函数直接调用 `p7/cue_split.py` 的。")
    md.append("- 线索标记：progression 题用 `has_cue_row`，+k 题用 `has_cue_x`。这批题就是 `cue_split.md` F2 用的留出题，标记是 `cue_flags.py` 重放出题、逐题核对后存下的，这里没有再重放。")
    md.append("- 核对（任何一项不符就停下）：")
    for c in R["checks"]:
        md.append(f"  - {c}")
    md.append("")
    md.append("重跑：在 `02_rpm_rule_fv/` 下 `uv run --with numpy --with pandas --with scipy python -I -B p7/cue_split_reverse.py`（不用模型；要先有 `cue_flags_llama.csv` 才会带上 Llama）；"
              "只改文字时加 `--md-only`。")
    open(os.path.join(OUT, "cue_split_reverse.md"), "w").write("\n".join(md) + "\n")


def main():
    jp = os.path.join(OUT, "cue_split_reverse.json")
    if "--md-only" in sys.argv[1:]:
        R = json.load(open(jp))
    else:
        R = compute()
        json.dump(R, open(jp, "w"), indent=1, ensure_ascii=False)
        for c in R["checks"]:
            log(f"check: {c}")
    write_md(R)
    log(f"wrote {OUT}/cue_split_reverse.md")


if __name__ == "__main__":
    main()
