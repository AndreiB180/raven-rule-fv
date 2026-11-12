"""P7 cue_split_llama (11/11): the cue-row split of cue_split.py (held-out F1, F2 and the rule transplant, table A) for
Llama-3.1-8B (P3; results/srvA_1108/Meta-Llama-3.1-8B), with the same comparisons, Holm families, bootstrap / permutation
counts and seeds as the four Qwen2.5 sizes. No model, no GPU.
  python -I -B p7/cue_split_llama.py              (run in 02_rpm_rule_fv/; numpy, pandas, scipy)
  python -I -B p7/cue_split_llama.py --md-only    rewrites cue_split_llama.md from cue_split_llama.json
Writes stats/p7/cue_flags_llama.csv (same columns as cue_flags.csv, scale = Llama-8B), cue_split_llama.json and
cue_split_llama.md. Nothing that already exists is changed.

How the existing code is reused
  cue_flags.py  is a script (it replays and writes cue_flags.csv when run), so it cannot be imported. Its function
                definitions (everything above its first "# ====" line: prompt parsing, cue_flags, the rebuilds of the
                original splits, the held-out replay, the transplant mean-loop search) are executed here unchanged from
                its source; the per-scale driver below (make_flags) repeats the script's module-level steps and checks
                for one model directory.
  cue_split.py  is imported; f1_rule, f2_prog, f2_plus, table_a, self_check, read_flags, the statistics and the markdown
                tables are its functions. Only the path of items.csv.gz differs (load_items_dir below repeats
                cue_split.load_items for an arbitrary directory).
Self-check, before Llama (STOP on any difference)
  1. flags: the 3B rows are regenerated through make_flags and must equal the 3B rows of cue_flags.csv cell by cell.
  2. split: 3B is recomputed through this script's path (regenerated flags, load_items_dir, the Holm grouping below)
     and every number is compared with the 3B entries of cue_split.json (F1, F2, +k, table A); the largest absolute
     deviation is reported.
  3. Llama on all items must reproduce stats/stats.json (heldout["Llama-8B"], transplant_Llama-8B) through
     cue_split.self_check: n, accuracies, the best other vector, point estimates, raw and Holm p.
"""
import io
import json
import math
import os
import random
import sys
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import cue_split as CS  # noqa: E402

RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "stats", "p7")
SRVA = os.path.join(RES, "srvA_1108")
LL = "Llama-8B"
# model -> (directory with v1_K2 / v2_prog_succ / stats_eval, transplant directory relative to results/)
MODELS = {"3B": (os.path.join(SRVA, "Qwen2.5-3B"), "v2_transplant"),
          LL: (os.path.join(SRVA, "Meta-Llama-3.1-8B"), os.path.join("srvA_1108", "Meta-Llama-3.1-8B", "v2_transplant"))}
log = CS.log
F = None            # cue_flags.py's definitions
ENDS = {}


def load_flag_defs():
    global F
    path = os.path.join(HERE, "cue_flags.py")
    src = open(path).read()
    cut = src.index("\n# ====")
    F = types.ModuleType("cue_flags_defs")
    F.__file__ = path
    argv, sys.argv = sys.argv, [path]
    try:
        exec(compile(src[:cut], path, "exec"), F.__dict__)
    finally:
        sys.argv = argv


# ---------------------------------------------------------------- flags of one model (cue_flags.py's module-level steps)
def make_flags(s, d1, tdir, used1, first1, used2, first2):
    G, K, check = F.G, F.K, F.check
    rows, info = [], {}
    c1 = json.load(open(os.path.join(d1, "v1_K2", "config.json")))
    a = c1["args"]
    check((a["seed"], a["K"], a["n_train"], a["n_valid"], a["n_test"]) == (0, K, 200, 120, 200),
          f"{s}: v1_K2 config args = seed 0, K 2, 200/120/200", "rebuild")
    check(all(first1[r] == [c1["example"][r][v] for v in ("full", "corrupted", "zero")] for r in F.ALL),
          f"{s}：按种子重建的 v1 第一道测试题的三个提示（完整、打乱、零样本）= `v1_K2/config.json` 的例子，5 条规则", "rebuild")
    c2 = json.load(open(os.path.join(d1, "v2_prog_succ", "config.json")))
    a = c2["args"]
    check((a["seed"], a["K"], a["n_train"], a["n_valid"], a["n_test"]) == (1, K, 120, 80, 120),
          f"{s}: v2_prog_succ config args = seed 1, K 2, 120/80/120", "rebuild")
    check(all(first2[t] == [c2["example"][t][v] for v in ("full", "corrupted", "zero")] for t in first2),
          f"{s}：重建的 v2 第一道测试题的提示 = `v2_prog_succ/config.json` 的例子，prog:-2/-1/+1/+2", "rebuild")
    # held-out replay
    meta = json.load(open(os.path.join(d1, "stats_eval", "meta.json")))
    summ = json.load(open(os.path.join(d1, "v1_K2", "summary.json")))
    ma = meta["args"]
    parts = tuple(ma.get("only", "v1,v2").split(","))
    targets = [x["target"] for x in meta["items"] if x["task"] == "v1"]
    expect = [r for r in G.RULES if r in summ["extracted"]] + (["copy"] if "copy" in summ["extracted"] else [])
    check(targets == expect, f"{s}: v1 targets of meta.json {targets} = summary.json extracted rules (+copy)", "heldout")
    rep = F.replay_heldout(targets, ma["seed"], ma["n_rule"], ma["n_prog"], parts, used1, used2)
    df = F.pd.read_csv(os.path.join(d1, "stats_eval", "items.csv.gz"),
                       usecols=["task", "target", "item", "cond", "answer", "matrix", "full_correct", "seen_as_shot"], dtype={"matrix": str})
    g = df.groupby(["task", "target", "item"])
    cols = ["matrix", "answer", "full_correct", "seen_as_shot"]
    check(bool((g[cols].nunique() == 1).all().all()), f"{s}: matrix, answer, full_correct, seen_as_shot constant within each item", "heldout")
    st = g[cols].first()
    rk = [(e["task"], e["target"], e["item"]) for e in rep]
    check(len(set(rk)) == len(rk) and set(rk) == set(st.index),
          f"{s}：留出题按种子重放（seed {ma['seed']}，n_rule {ma['n_rule']}，n_prog {ma['n_prog']}，v1 目标 {targets}），"
          f"题号集合 = `stats_eval/items.csv.gz` 的题号集合（{len(rk)} = {len(st)}，不多不少）", "heldout")
    nm = sum(F.mstr(e["matrix"]) == st.loc[k_, "matrix"] for e, k_ in zip(rep, rk))
    na = sum(int(e["answer"]) == int(st.loc[k_, "answer"]) for e, k_ in zip(rep, rk))
    nsh = sum(bool(e["seen_as_shot"]) == bool(st.loc[k_, "seen_as_shot"]) for e, k_ in zip(rep, rk))
    check(nm == na == nsh == len(rk), f"{s}：重放的矩阵 {nm}/{len(rk)}、答案 {na}/{len(rk)}、seen_as_shot {nsh}/{len(rk)} 和 `items.csv.gz` 逐题相同", "heldout")
    for e, k_ in zip(rep, rk):
        r_ = F.heldout_row(s, e)
        r_["full_correct"] = bool(st.loc[k_, "full_correct"])
        rows.append(r_)
    info["heldout"] = {"n_items": len(rk), "n_rows": len(df), "targets": targets}
    log(f"{s}: stats_eval replay matches items.csv.gz ({len(rk)} items)")
    # transplant
    stored = json.load(open(os.path.join(tdir, "items.json")))["items"]
    args = json.load(open(os.path.join(tdir, "args.json")))
    if "note" in args:
        ok_args, targs = "K=2 seed=3 n=100 n_mean=100" in args["note"], {"K": 2, "seed": 3, "n": 100, "n_mean": 100}
    else:
        ok_args, targs = True, {k: args[k] for k in ("K", "seed", "n", "n_mean")}
    check(ok_args and targs == {"K": K, "seed": 3, "n": 100, "n_mean": 100} and len(stored) == 100,
          f"{s}: transplant2.py args K=2 seed=3 n=100 n_mean=100, 100 items in items.json", "transplant")
    seed, n_mean = targs["seed"], targs["n_mean"]
    if (seed, n_mean) not in ENDS:
        r0 = F.WordRandom(seed)
        for d in F.DS:
            def prog_matrix(d=d):
                while True:
                    m = G.gen_matrix("progression", r0)
                    if m[0][1] - m[0][0] == d:
                        return m
            cnt = 0
            while cnt < n_mean:
                it = G.make_item("progression", prog_matrix())
                if it is None:
                    continue
                G.build_prompt(it, [prog_matrix() for _ in range(K)], "full", r0)
                cnt += 1
        w_all = r0.words
        ends, _ = F.mean_loop_ends(seed, n_mean, w_all + F.MAX_EXTRA_WORDS)
        cur, pos, n_ok = random.Random(seed), 0, 0
        for o in sorted(ends):
            while pos < o:
                cur.getrandbits(32)
                pos += 1
            n_ok += cur.getstate() == ends[o][0]
        check(n_ok == len(ends) and w_all in ends and ends[w_all][2] == 0, f"seed {seed}: mean-loop end states = seed state advanced word by word", "transplant")
        ENDS[(seed, n_mean)] = (w_all, ends)
    w_all, ends = ENDS[(seed, n_mean)]
    found = next((o for o in sorted(ends) if F.reproduces(ends[o][0], stored)), None)
    check(found is not None, f"{s}: some reachable end state of the mean loop reproduces all 100 items of items.json", "transplant")
    wk = random.Random()
    wk.setstate(ends[found][0])
    items = F.transplant_items(wk, 100)
    nmatch = sum(F.same_item(a_, b_) for a_, b_ in zip(items, stored))
    nprom = sum(a_["ctx"][c] == b_["ctx"][c] for a_, b_ in zip(items, stored) for c in ("corrupted", "full_K0", f"full_K{K}"))
    check(nmatch == 100 and nprom == 300,
          f"{s}：移植题重放（seed 3，均值循环多抽 {found - w_all} 个随机字，最少 {ends[found][2]} 道答错）："
          f"{nmatch}/100 题和 `v2_transplant/items.json` 相同（矩阵、d、两个答案），{nprom}/300 个提示逐字相同", "transplant")
    t = F.pd.read_csv(os.path.join(tdir, "transplant_items.csv"))
    tt = t.groupby("item")[["d", "a_dist3", "a_prog"]].nunique()
    tf = t.groupby("item")[["d", "a_dist3", "a_prog"]].first()
    check(sorted(t.item.unique()) == list(range(100)) and bool((tt == 1).all().all())
          and all((int(tf.loc[i, "d"]), int(tf.loc[i, "a_dist3"]), int(tf.loc[i, "a_prog"])) == (it["d"], it["a_d3"], it["a_pr"])
                  for i, it in enumerate(items)),
          f"{s}：`transplant_items.csv`（{len(t)} 行）的题号 0–99 的 d、a_dist3、a_prog 和重放的一致", "transplant")
    for n, it in enumerate(items):
        lab = f"{s} transplant item {n}"
        m = it["matrix"]
        f = F.matrix_item_flags(it["ctx"][f"full_K{K}"], it["ctx"]["corrupted"], m, it["shots"], "distribute_three", lab, alt=it["a_pr"])
        r0_, q0_, nb0 = F.parse(it["ctx"]["full_K0"])
        F.check_item(r0_ == [(0, j, list(r)) for j, r in enumerate(m[:2])] and q0_ == list(m[2][:2]) and nb0 == 1, "full_K0 prompt = the query matrix alone", lab)
        row = {"source": "transplant", "scale": s, "task": "transplant", "target": "dist3|prog", "item": n, "matrix": F.mstr(m),
               "answer": it["a_d3"], "alt_answer": it["a_pr"], "d": it["d"], "k": None, "seen_as_shot": None, "full_correct": None}
        row.update(f)
        row["has_cue_row_K0"] = any(c[:2] == q0_ for *_, c in r0_)
        row["replay"] = "seed+mean_loop"
        rows.append(row)
    info["transplant"] = {"w_all": w_all, "found": found, "extra_words": found - w_all, "min_wrong": ends[found][2]}
    log(f"{s}: transplant replay matches items.json (all-correct + {found - w_all} words)")
    return rows, info


COLS = ["source", "scale", "task", "target", "item", "matrix", "answer", "alt_answer", "d", "k", "seen_as_shot", "full_correct",
        "has_cue_row", "has_cue_row_intact", "n_cue_rows", "cue_where", "cue_value_corrupted", "cue_value_intact",
        "cue_corrupted_is_answer", "cue_intact_is_answer", "cue_corrupted_is_alt", "cue_intact_is_alt", "has_cue_row_K0",
        "has_cue_x", "cue_x_label_corrupted", "cue_x_label_intact", "context_intact", "labels_corrupted", "replay"]


def flags_csv(rows):
    """cue_flags.py's output table (same column order, dtypes and row order) as CSV text"""
    D = F.pd.DataFrame(rows)
    for c in ("d", "k", "alt_answer"):
        D[c] = D[c].astype("Int64")
    torder = {t: i for i, t in enumerate(F.V1_ORDER + F.V2_ORDER + ["dist3|prog"])}
    D["_s"], D["_t"] = D.source.map({"stats_eval": 0, "transplant": 1}), D.target.map(torder)
    D = D.sort_values(["_s", "task", "_t", "item"]).reset_index(drop=True)
    assert not D.duplicated(["source", "scale", "task", "target", "item"]).any() and bool((D.has_cue_row == D.has_cue_row_intact).all())
    buf = io.StringIO()
    D[COLS].to_csv(buf, index=False)
    return buf.getvalue()


# ---------------------------------------------------------------- the split of one model (cue_split.compute's loop body)
def load_items_dir(d1):
    """cue_split.load_items for an arbitrary model directory"""
    np, pd = CS.np, CS.pd
    df = pd.read_csv(os.path.join(d1, "stats_eval", "items.csv.gz"), dtype={"matrix": str})
    lp, ans = df[CS.LPS].to_numpy(), df.answer.to_numpy().astype(int)
    i = np.arange(len(df))
    oth = lp.copy()
    oth[i, ans] = -np.inf
    isd = df.top_is_digit.astype(bool).to_numpy()
    df["margin"] = lp[i, ans] - oth.max(1)
    df["correct"] = isd & (lp.argmax(1) == ans)
    df["top1"] = np.where(isd, lp.argmax(1), -1)
    return df


def split_model(s, d1, FLAG, R):
    df = load_items_dir(d1)
    g = df.groupby(["task", "target", "item"]).agg(matrix=("matrix", "first"), answer=("answer", "first"), fc=("full_correct", "first"))
    keys = {(s, t_, g_, int(i)) for t_, g_, i in g.index}
    have = {k_ for k_ in FLAG if k_[0] == s and FLAG[k_]["source"] == "stats_eval"}
    if keys != have:
        raise SystemExit(f"STOP: {s}: item keys of items.csv.gz and the flags differ")
    bad = [k_ for k_, r_ in zip(g.index, g.itertuples(index=False))
           if FLAG[(s, *k_[:2], int(k_[2]))]["matrix"] != r_.matrix or FLAG[(s, *k_[:2], int(k_[2]))]["answer"] != int(r_.answer)
           or FLAG[(s, *k_[:2], int(k_[2]))]["full_correct"] != str(bool(r_.fc))]
    if bad:
        raise SystemExit(f"STOP: {s}: matrix / answer / full_correct differ between items.csv.gz and the flags: {bad[:3]}")
    R["F1"][s] = {r: CS.f1_rule(s, df, r, FLAG) for r in CS.RULES}
    R["F2"][s] = {str(int(a)): CS.f2_prog(s, df, FLAG, a) for a in (3.0, 1.0)}
    R["plus"][s] = {str(int(a)): CS.f2_plus(s, df, FLAG, a) for a in (3.0, 1.0)}
    for sub in CS.SUBS:                       # Holm within the model and subset over section F's 16 tests, as cue_split.compute
        fam = [R["F1"][s][r]["sub"][sub][t] for r in CS.RULES if R["F1"][s][r] and R["F1"][s][r]["sub"][sub] for t in CS.F1T]
        for blk in (R["F2"][s]["3"]["sub"][sub], R["plus"][s]["3"]["sub"][sub]):
            if blk:
                fam += [blk["acc"], blk["lgt"]]
        for x, q in zip(fam, CS.holm([x["p"] for x in fam])):
            x["p_holm"], x["holm_family"] = q, len(fam)
    R["A"][s] = CS.table_a(RES, s, FLAG)
    conds = sorted(df.cond.unique())
    return f"{s}：`items.csv.gz`（{len(df)} 行，{len(keys)} 道题）和线索标记的题号集合、矩阵、答案、full_correct 全部一致", conds


def leaves(a, b, path=""):
    """paired numeric leaves of two nested structures; STOP if the structures differ"""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            raise SystemExit(f"STOP: self-check: keys differ at {path}: {sorted(set(a) ^ set(b))}")
        for k in a:
            yield from leaves(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise SystemExit(f"STOP: self-check: lengths differ at {path}")
        for i, (x, y) in enumerate(zip(a, b)):
            yield from leaves(x, y, f"{path}/{i}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        yield path, float(a), float(b)
    elif a != b:
        raise SystemExit(f"STOP: self-check: {path}: {a!r} != {b!r}")
    else:
        yield path, None, None


def compute():
    CS.load_libs()
    load_flag_defs()
    used1, first1 = F.rebuild_v1()
    used2, first2 = F.rebuild_v2()
    log("rebuilt rule_fv.py seed 0 and prog_succ.py seed 1 train / valid data")
    checks = []
    # ---- self-check 1: 3B flags through make_flags = the 3B rows of cue_flags.csv
    n0 = len(F.CHECKS)
    rows3, _ = make_flags("3B", MODELS["3B"][0], os.path.join(RES, MODELS["3B"][1]), used1, first1, used2, first2)
    mine = F.pd.read_csv(io.StringIO(flags_csv(rows3)), dtype=str, keep_default_na=False)
    ref = F.pd.read_csv(os.path.join(OUT, "cue_flags.csv"), dtype=str, keep_default_na=False)
    ref = ref[ref.scale == "3B"].reset_index(drop=True)
    if list(mine.columns) != list(ref.columns) or mine.shape != ref.shape or not (mine.values == ref.values).all():
        raise SystemExit("STOP: self-check 1: regenerated 3B flags differ from cue_flags.csv")
    checks.append(f"自检 1（线索标记）：用本脚本的路径把 3B 重放一遍，{mine.shape[0]} 行 × {mine.shape[1]} 列和 `cue_flags.csv` 里 3B 的行逐格相同"
                  f"（其中有线索行的 {int((mine.has_cue_row == 'True').sum())} 行）")
    scratch = os.environ.get("CUE_SCRATCH") or OUT
    p3 = os.path.join(scratch, "_selfcheck_flags_3B.csv")
    open(p3, "w").write(flags_csv(rows3))
    FLAG3, _ = CS.read_flags(p3)
    os.remove(p3)
    # ---- self-check 2: 3B split through this script's path = cue_split.json
    CS.TDIR["3B"] = MODELS["3B"][1]
    R3 = {"F1": {}, "F2": {}, "plus": {}, "A": {}}
    split_model("3B", MODELS["3B"][0], FLAG3, R3)
    R3 = CS.clean(R3)
    J0 = json.load(open(os.path.join(OUT, "cue_split.json")))
    nnum = nother = 0
    dev = {"F1": 0.0, "F2": 0.0, "plus": 0.0, "A": 0.0}
    for sec in dev:
        for path, x, y in leaves(R3[sec]["3B"], J0[sec]["3B"], sec):
            if x is None:
                nother += 1
                continue
            nnum += 1
            dev[sec] = max(dev[sec], abs(x - y))
    mx = max(dev.values())
    if mx > 1e-9:
        raise SystemExit(f"STOP: self-check 2: 3B recomputation differs from cue_split.json (max abs deviation {mx})")
    ncell = {"F1": 3 * 3, "F2": 2 * 3, "plus": 2 * 2, "A": 3}
    checks.append(f"自检 2（拆分）：用本脚本的路径（重放的标记、自己的读表函数、同样的 Holm 分组）重算 3B，和 `cue_split.json` 的 3B 逐个数字比："
                  f"F1（3 条规则 × 全部 / 有 / 无线索行，含有 − 无的置换检验和照抄统计）、F2 progression（α=3、1 × 3 个子集）、"
                  f"F2 → +k（α=3、1）、表 A（3 个子集 × 6 个检验，含逐题 top-1）共 {nnum} 个数、{nother} 个非数值项全部相同，"
                  f"最大绝对偏差 {mx:.1e}（F1 {dev['F1']:.1e}，F2 {dev['F2']:.1e}，+k {dev['plus']:.1e}，表 A {dev['A']:.1e}；"
                  f"点估计、区间端点、原始 p、Holm p、置换 p 都在内）")
    log(f"self-check 2 passed: {nnum} numbers, max abs deviation {mx:.1e}")
    # ---- Llama
    d1, trel = MODELS[LL]
    rowsL, info = make_flags(LL, d1, os.path.join(RES, trel), used1, first1, used2, first2)
    csv = flags_csv(rowsL)
    pL = os.path.join(OUT, "cue_flags_llama.csv")
    open(pL, "w").write(csv)
    FLAG, nchk = CS.read_flags(pL)
    checks += [m for sec, m in F.CHECKS[n0:] if m.startswith(LL + "：")]
    checks.append(f"`cue_flags_llama.csv` 共 {nchk} 行（留出题 {info['heldout']['n_items']}，移植题 100）：每行的 has_cue_row（+k 题是 has_cue_x）"
                  f"和打乱版的线索值都能从 context_intact / labels_corrupted 两列重算出来，全部一致；逐题结构检查 "
                  f"{sum(F.ITEM_CHECKS.values())} 次（含自检的 3B）全部通过")
    CS.TDIR[LL] = trel
    R = {"F1": {}, "F2": {}, "plus": {}, "A": {}, "n_flags": nchk}
    msg, conds = split_model(LL, d1, FLAG, R)
    checks.append(msg)
    J = json.load(open(os.path.join(ROOT, "stats", "stats.json")))
    sizes, CS.SIZES = CS.SIZES, [LL]
    try:
        msgs, cid = CS.self_check(R, J)
    finally:
        CS.SIZES = sizes
    checks += ["自检 3，" + m for m in msgs]
    checks.append(f"全部题上的 bootstrap 区间和 `stats.json`（`stats_tables.md` F1、F2 的 Llama-8B 行）比，端点最多差 {100 * cid['acc']:.1f} 个百分点（准确率）、"
                  f"{cid['lgt']:.3f} nats（logit 差），来自重抽样的随机数不同")
    # which Qwen scale has the same transplant items / the same held-out items
    ref = F.pd.read_csv(os.path.join(OUT, "cue_flags.csv"), dtype=str, keep_default_na=False)
    new = F.pd.read_csv(pL, dtype=str, keep_default_na=False)
    same = {}
    for src in ("transplant", "stats_eval"):
        a = new[new.source == src][["task", "target", "item", "matrix", "context_intact", "labels_corrupted"]].reset_index(drop=True)
        same[src] = [z for z in CS.SIZES if (lambda b: b.shape == a.shape and (b.values == a.values).all())(
            ref[(ref.source == src) & (ref.scale == z)][a.columns].reset_index(drop=True))]
    R["same_items_as"] = same
    R["ci_max_diff"] = cid
    R["selfcheck_3B"] = {"n_numbers": nnum, "n_other": nother, "max_abs_dev": mx, "by_section": dev, "flag_rows": int(mine.shape[0])}
    R["replay"] = info
    R["conds"] = conds
    R["checks"] = checks
    R["files"] = {"flags": "stats/p7/cue_flags_llama.csv", "stats_json": "stats/stats.json",
                  "items": "results/srvA_1108/Meta-Llama-3.1-8B/stats_eval/items.csv.gz",
                  "transplant": os.path.join("results", trel, "transplant_items.csv")}
    R["settings"] = {"bootstrap": CS.B, "permutations": CS.NPERM}
    return CS.clean(R)


# ---------------------------------------------------------------- markdown
def summary_lines(R, Q):
    """要点. Every number comes from R (Llama) and Q (cue_split.json, the Qwen sizes); the qualitative statements are checked
    against the numbers first (STOP if they no longer hold)."""
    s = LL
    QS = ["3B", "7B", "14B", "32B"]
    F1, F2, PL, A = R["F1"][s], R["F2"][s], R["plus"][s], R["A"][s]
    fd, fp = CS.fd, CS.fp
    mi = lambda x: x.replace("-", "−")
    fdm = lambda t, pct=True: mi(fd(t, pct))
    ph = lambda t: t.get("p_holm", t["p"])
    pe = lambda p: "p < 0.001" if p < 1e-3 else f"p = {p:.3f}"
    pc0 = lambda v: f"{100 * v[0] / v[1]:.0f}%"
    f1 = lambda r, sub, t="acc_vs_best": F1[r]["sub"][sub][t]
    f2 = lambda sub, t="acc", a="3": F2[a]["sub"][sub][t]
    ta = lambda sub, lab: next(x for x in A["sub"][sub]["tests"] if x["label"] == lab)
    qspan = lambda g: " / ".join(pp(g(z) / 100) for z in QS)

    def pp(x):
        v = f"{100 * x:+.0f}"
        return "0" if v in ("+0", "-0") else mi(v)

    rate = lambda v: 100 * v[0] / v[1]

    def need(c, what):
        if not c:
            raise SystemExit(f"STOP: the summary text no longer matches the numbers ({what}); rewrite summary_lines")

    tests = [(f"F1 {r} {t}", f1(r, "all", t), f1(r, "nocue", t)) for r in CS.RULES for t in CS.F1T] + \
            [(f"F2 {t}", f2("all", t), f2("nocue", t)) for t in ("acc", "lgt")] + \
            [(f"+k {t}", PL["3"]["sub"]["all"][t], PL["3"]["sub"]["nocue"][t]) for t in ("acc", "lgt")]
    lost = [n for n, a, b in tests if ph(a) < .05 <= ph(b)]
    gained = [n for n, a, b in tests if ph(b) < .05 <= ph(a)]
    flip = [n for n, a, b in tests if a["m"] * b["m"] < 0]
    need(lost == ["F2 acc"] and not gained and not flip, f"significance / sign changes {lost} {gained} {flip}")
    need(all(ph(b) < 1e-3 for n, a, b in tests if n != "F2 acc"), "every other F test Holm p < 0.001 without cue rows")
    need(f2("nocue", "own")[0] == f2("nocue", "own")[1] and rate(f2("nocue", "pooled")) > 90, "F2 no-cue accuracies at the ceiling")
    need(f2("nocue", a="1")["p"] >= .05 and f2("nocue", "lgt", a="1")["p"] < 1e-3, "F2 alpha 1 without cue rows")
    TA4 = ("greyed prog vs random", "K2 swap vs swap_const", "K2 swap vs swap_rand", "greyed dist3 vs random")
    need(all(ta("nocue", lab)["p_holm"] < 1e-3 for lab in TA4), "table A controls")
    need(ta("nocue", "K2 vs K0 swap a=0.5")["p_holm"] >= .05 and ta("all", "K2 vs K0 swap a=0.5")["p_holm"] >= .05, "table A K2 vs K0")
    need(all(PL[a]["n_cue_x"] == 0 for a in ("3", "1")), "+k cue items")
    share = lambda d: f"{100 * (d['cue']['n'] if d['cue'] else 0) / d['all']['n']:.0f}%"
    chg = lambda g: pp(g("nocue")["m"] - g("all")["m"])
    mx = max(abs(rate(x[k]) - rate(y[k])) for x, y in zip(A["sub"]["all"]["tests"], A["sub"]["nocue"]["tests"]) for k in ("a", "b"))
    cc, cp, c2 = F1["constant"]["copy"], F1["progression"]["copy"], F2["3"]["copy"]
    d3c = F1["distribute_three"]["copy"]
    dfa, dfl = F2["3"]["diff"]["acc"], F2["3"]["diff"]["lgt"]
    oc = F1["constant"]["diff"]["own"]
    need(f2("nocue")["m"] < f2("all")["m"] and dfa["m"] > 0, "F2 alpha 3 shrinks without cue rows")
    need(f2("nocue")["n"] >= 20 and F1["distribute_three"]["sub"]["cue"]["n"] < 20, "small subsets")
    qf2 = lambda z, sub, t="acc", a="3": Q["F2"][z][a]["sub"][sub][t]
    qf1 = lambda z, r, sub, t="acc_vs_best": Q["F1"][z][r]["sub"][sub][t]
    gp = lambda sub: ta(sub, "greyed prog vs random")
    L = ["## 要点\n"]
    L.append(f"1. 去掉线索行以后，Llama-8B 的 F1、F2 和表 A 结论方向都没有变（没有哪个效应变号）。按 Holm 校正后的 p，有一格从显著变成不显著："
             f"F2 按 d 的向量对合并向量（α=3）的准确率差，全部题 {fdm(f2('all'))}（{pe(ph(f2('all')))}），无线索行的 {f2('nocue')['n']} 题上 "
             f"{fdm(f2('nocue'))}，{pe(ph(f2('nocue')))}。这一格碰到了上限：无线索行的题上按 d 的向量答对 {f2('nocue', 'own')[0]}/{f2('nocue', 'own')[1]}，"
             f"合并向量 {f2('nocue', 'pooled')[0]}/{f2('nocue', 'pooled')[1]}。同一格的 logit 差没有变小，仍然显著："
             f"{fdm(f2('nocue', 'lgt'), False)} nats，{pe(ph(f2('nocue', 'lgt')))}（全部题 {fdm(f2('all', 'lgt'), False)}）。"
             f"Qwen 上同一格也是变小最多的（3B 变成不显著，p = {Q['F2']['3B']['3']['sub']['nocue']['acc']['p_holm']:.3f}）。"
             f"其余 15 个 F 节检验（F1 三条规则 × 4，F2 的 logit 差，+k × 2）在无线索行的题上 Holm 校正后全部 p < 0.001；"
             f"表 A 四组“干预 − 对照”Holm p < 0.001，完整 K=2 对 K=0（α=0.5）仍不显著（{fp(ta('nocue', 'K2 vs K0 swap a=0.5')['p_holm'])}，两边都是 "
             f"{ta('nocue', 'K2 vs K0 swap a=0.5')['a'][0]}/{ta('nocue', 'K2 vs K0 swap a=0.5')['a'][1]}）。"
             f"Qwen 32B 混合 d 的 progression 准确率差变不显著那一格，Llama 上没有出现（{fdm(f1('progression', 'nocue'))}，p < 0.001）。")
    L.append("2. 效应变了多少（无线索行减全部题；括号里是带线索行的题所占比例和无线索行的题数；后面是 Qwen 3B / 7B / 14B / 32B 的同一个数）：")
    for r, nm in (("distribute_three", "F1 dist3"), ("constant", "F1 constant"), ("progression", "F1 混合 d 的 progression")):
        L.append(f"   - {nm}（{share(F1[r]['sub'])}，n = {F1[r]['sub']['nocue']['n']}）：准确率差 {fdm(f1(r, 'all'))} → {fdm(f1(r, 'nocue'))}"
                 f"（{chg(lambda sub: f1(r, sub))}；Qwen {qspan(lambda z: 100 * (qf1(z, r, 'nocue')['m'] - qf1(z, r, 'all')['m']))}），"
                 f"logit 差 {fdm(f1(r, 'all', 'lgt_vs_best'), False)} → {fdm(f1(r, 'nocue', 'lgt_vs_best'), False)} nats；")
    L.append(f"   - F2 按 d − 合并，α=3（{share(F2['3']['sub'])}，n = {f2('nocue')['n']}）：准确率差 {fdm(f2('all'))} → {fdm(f2('nocue'))}"
             f"（{chg(lambda sub: f2(sub))}；Qwen {qspan(lambda z: 100 * (qf2(z, 'nocue')['m'] - qf2(z, 'all')['m']))}），"
             f"{pe(ph(f2('nocue')))}；logit 差 {fdm(f2('all', 'lgt'), False)} → {fdm(f2('nocue', 'lgt'), False)} nats；")
    L.append(f"   - F2 → +k（0%）：不变，k 相同 − k 不同 {fdm(PL['3']['sub']['all']['acc'])}；")
    L.append(f"   - 表 A（{100 * A['n_cue'] / A['sub']['all']['n']:.0f}%，带线索行的 {A['n_cue']} 题）：每个比例最多变 {mx:.1f} 个百分点。"
             f"带线索行的 {A['n_cue']} 题上置灰 +prog α=3 答 prog 的是 {gp('cue')['a'][0]}/{gp('cue')['a'][1]}，无线索行 {gp('nocue')['a'][0]}/{gp('nocue')['a'][1]}"
             f"（“干预 − 对照”的有 − 无：{fdm(A['diff']['greyed prog vs random'])}，未校正置换 p = {fp(A['diff']['greyed prog vs random']['p'])}，n = {A['n_cue']} 太小，只作记录）。")
    L.append(f"3. Llama 也照抄线索行。不注入时，有线索行的题 top-1 就是线索格里那个错数字的：F1 constant {pc0(cc['none']['copy'])}"
             f"（{cc['none']['copy'][0]}/{cc['none']['copy'][1]}），v1 progression {pc0(cp['none']['copy'])}（{cp['none']['copy'][0]}/{cp['none']['copy'][1]}），"
             f"v2 progression {pc0(c2['none']['copy'])}（{c2['none']['copy'][0]}/{c2['none']['copy'][1]}）；同一道题别的上下文行的第三格是 "
             f"{100 * cc['none']['base']:.0f}% / {100 * cp['none']['base']:.0f}% / {100 * c2['none']['base']:.0f}%。"
             f"dist3 有线索行的只有 {d3c['n_elig']} 题（照抄 {d3c['none']['copy'][0]}/{d3c['none']['copy'][1]}，别的行 {100 * d3c['none']['base']:.0f}%），看不出什么。"
             f"v2 progression 不注入的准确率，有线索行 {pc0(f2('cue', 'none'))}，无线索行 {pc0(f2('nocue', 'none'))}"
             f"（置换 p = {F2['3']['diff']['none']['p']:.3f}）。")
    L.append(f"4. 和 Qwen 一样，F2（α=3）里线索行压低的是合并向量：有线索行的题上合并向量答对 {pc0(f2('cue', 'pooled'))}，照抄线索 {pc0(c2['pooled']['copy'])}；"
             f"按 d 的向量答对 {pc0(f2('cue', 'own'))}，照抄 {pc0(c2['own']['copy'])}。无线索行的题上合并向量 {pc0(f2('nocue', 'pooled'))}、"
             f"按 d 的向量 {pc0(f2('nocue', 'own'))}。按 d − 合并的准确率差，有线索行的题比无线索行的大 {fdm(dfa)} 个百分点（置换 p = {fp(dfa['p'])}），"
             f"logit 差的“有 − 无”是 {fdm(dfl, False)}（p = {fp(dfl['p'])}）。"
             f"α=1 时 Llama 的两种向量在无线索行的题上也都到顶（{f2('nocue', 'own', '1')[0]}/{f2('nocue', 'own', '1')[1]} 对 "
             f"{f2('nocue', 'pooled', '1')[0]}/{f2('nocue', 'pooled', '1')[1]}），准确率差 {fdm(f2('nocue', a='1'))}（未校正 p = {fp(f2('nocue', a='1')['p'])}，"
             f"全部题 {fdm(f2('all', a='1'))}），logit 差 {fdm(f2('nocue', 'lgt', '1'), False)}（p < 0.001）；Qwen 在 α=1 时不到顶，这一点和 Qwen 不同。"
             f"F1 constant：constant 向量在有线索行的题上答对 {pc0(f1('constant', 'cue', 'own'))}，无线索行 {pc0(f1('constant', 'nocue', 'own'))}"
             f"（置换 p = {fp(oc['p'])}），注入以后仍照抄线索的 {pc0(cc['own']['copy'])}。")
    small = [f"F1 dist3 有线索行 {F1['distribute_three']['sub']['cue']['n']} 题", f"表 A 有线索行 {A['n_cue']} 题"]
    L.append(f"5. n 小的子集：{'、'.join(small)}（都不到 20 题，这两格的区间和 p 只能当参考）；F2 无线索行 {f2('nocue')['n']} 题，"
             f"F1 progression 有线索行 {F1['progression']['sub']['cue']['n']} 题。")
    L.append(f"6. 写报告时：Llama-8B 的 dist3、constant、混合 d 的 progression 特异性、+k 互换和表 A 都可以照原样写。"
             f"F2 按 d 对合并的准确率差（α=3，全部题 {fdm(f2('all'))}）不能单独引：{share(F2['3']['sub'])} 的题带线索行，无线索行的题上是 "
             f"{fdm(f2('nocue'))}（Holm {pe(ph(f2('nocue')))}，按 d 的向量 {pc0(f2('nocue', 'own'))}、合并向量 {pc0(f2('nocue', 'pooled'))}，到顶了），要同时给 logit 差 {fdm(f2('nocue', 'lgt'), False)} nats。"
             f"缺的东西见第 5 节。")
    return L


def write_md(R):
    Q = json.load(open(os.path.join(OUT, "cue_split.json")))
    scratch = os.environ.get("CUE_SCRATCH") or OUT
    tmp = os.path.join(scratch, "_cue_split_llama_tables.md")
    sizes, CS.SIZES = CS.SIZES, [LL]
    try:
        CS.write_md(dict(R, checks=[]), tmp, [])
    finally:
        CS.SIZES = sizes
    txt = open(tmp).read()
    os.remove(tmp)
    body = txt[txt.index("## 1. "):txt.index("## 5. ")]
    same_t = R["same_items_as"]["transplant"]
    rep = [("+k 题按 has_cue_x（有 x = q 的示例行）拆：四个规模、两个 α 都是 0 道", "+k 题按 has_cue_x（有 x = q 的示例行）拆：两个 α 都是 0 道"),
           ("14B 和 32B 是同一批题。", f"Llama-8B 的 100 道移植题和 Qwen {'、'.join(same_t)} 的是同一批（提示逐字相同）。" if same_t
            else "Llama-8B 的 100 道移植题和四个 Qwen 规模的都不是同一批（均值循环里答错的题数不同，随机数流错开了）。"),
           ("数字在 `cue_split.json`", "数字在 `cue_split_llama.json`"), ("| 规模 |", "| 模型 |")]
    for a, b in rep:
        if a not in body:
            raise SystemExit(f"STOP: cue_split.write_md no longer contains {a!r}")
        body = body.replace(a, b)
    md = ["# 线索行拆分：Llama-3.1-8B 的留出重测（F1、F2）和规则移植（表 A）（P7 cue_split_llama，11/11）\n",
          "`cue_split.md` 只拆了 Qwen2.5 的四个规模。这里用同一套口径把 P3 的 Llama-3.1-8B（`results/srvA_1108/Meta-Llama-3.1-8B/`）拆一遍："
          "同样的比较、同样的 Holm 分组（F 节每个子集 16 个检验，有线索行的子集没有 +k 题所以 14 个；表 A 每个子集 6 个）、"
          "bootstrap 2000 次（种子 0）、置换 10000 次（种子 1）。线索行的定义见 `cue_split.md` 开头；Llama 每题有没有线索行是这次按原种子重放出题、"
          "和存下的数据逐题核对后得到的（`cue_flags_llama.csv`，列和 `cue_flags.csv` 相同）。不需要模型。\n"]
    md += summary_lines(R, Q)
    md.append("")
    md.append(body.rstrip() + "\n")
    md.append("## 5. 方法、缺的东西和核对\n")
    md.append("- 定义、检验、线索标记的算法都和 `cue_split.md` 第 5 节相同：统计函数、F1 / F2 / 表 A 的拆分函数和各张表都是直接调用 `p7/cue_split.py` 的；"
              "重放出题用的是 `p7/cue_flags.py` 里的函数（原样执行它的函数定义部分）。")
    same_h = R["same_items_as"]["stats_eval"]
    md.append(f"- Llama 的留出题：v1 目标是 {' / '.join(R['replay']['heldout']['targets'])}（arithmetic 的向量也提取了），"
              + (f"留出题和 Qwen {'、'.join(same_h)} 的是同一批（矩阵、示例、打乱后的标签逐题相同）。" if same_h else "留出题和四个 Qwen 规模的不是同一批。")
              + f"移植题的均值循环比全对多抽 {R['replay']['transplant']['extra_words']} 个随机字（至少 {R['replay']['transplant']['min_wrong']} 道答错）。")
    md.append("- 缺的 / 没做的：")
    md.append("  - P1 的重新划分（`prog_resplit`，F4：|d|=2 平衡的留出题、按原测试集构成加权）只跑了 Qwen 四个规模，Llama 没有这份逐题数据，"
              "所以 Llama 的 F2 无线索行子集里 |d|=2 只有表里那几题，没法像 Qwen 那样和 F4 对照。")
    md.append("  - `stats_eval` 给 Llama 注入的条件和 Qwen 相同（F1、F2、+k 都有逐题数据）；Rule-VoE、位置修补、k 扫描不在线索行拆分的范围里（`cue_split.md` 也没拆）。")
    md.append("  - arithmetic、copy 两个目标的留出题有逐题数据和线索标记（在 `cue_flags_llama.csv` 里），F1 只报三条规则，和 `cue_split.md` 一样，这里没有另加。")
    md.append("- 核对（任何一项不符就停下）：")
    for c in R["checks"]:
        md.append(f"  - {c}")
    md.append("")
    md.append("重跑：在 `02_rpm_rule_fv/` 下 `uv run --with numpy --with pandas --with scipy python -I -B p7/cue_split_llama.py`（不用模型，"
              "本机约 4 分钟）；只改文字时加 `--md-only`，从 `cue_split_llama.json` 重写本文件。")
    open(os.path.join(OUT, "cue_split_llama.md"), "w").write("\n".join(md) + "\n")


def main():
    jp = os.path.join(OUT, "cue_split_llama.json")
    if "--md-only" in sys.argv[1:]:
        R = json.load(open(jp))
    else:
        R = compute()
        json.dump(R, open(jp, "w"), indent=1, ensure_ascii=False)
        for c in R["checks"]:
            log(f"check: {c}")
    write_md(R)
    log(f"wrote {OUT}/cue_split_llama.md")


if __name__ == "__main__":
    main()
