"""P7 cue_flags (11/09): which test prompts contain a "cue row", for the held-out re-test (stats_eval.py; stats_tables.md
F1, F2) and the rule transplant (transplant2.py; table A). No model, no GPU.

Cue row
  rpm_gen.build_prompt's corrupted variant keeps the first two cells of every context row (K = 2 solved example matrices,
  then the query matrix's two complete rows) and shuffles the third cells across all of them until no row obeys the rule
  (corrupt_rows). A context row whose first two cells equal the query row's (q0, q1) then shows a wrong third cell right
  next to the query's own pattern; the P1 re-split review found that the model tends to copy it.
  Per item (CSV columns, one row per item):
    has_cue_row           some context row of the corrupted prompt, in a shot or in the query matrix, starts with (q0, q1)
    has_cue_row_intact    the same test on the intact prompt (stats_eval: the clean_full prompt; transplant: full_K2).
                          Corruption keeps the first two cells, so it equals has_cue_row (checked, not assumed)
    n_cue_rows, cue_where shot<s>:row<r> or query:row<r>, prompt order, ";" between several
    cue_value_corrupted   third cell of the cue row(s) in the corrupted prompt ("/" between several, prompt order)
    cue_value_intact      the same cell in the intact prompt
    cue_corrupted_is_answer, cue_intact_is_answer: a cue row shows the item's answer there (False without a cue row)
    transplant rows: answer = the dist3 answer a, alt_answer = the progression answer a+3d, cue_*_is_alt; has_cue_row_K0
                          for the full_K0 prompt (no shots; make_item rejects a query row that starts like a context row)
    +k items (stats_eval v2 plus:k; demonstrations [x] [x+k], query [q] [): has_cue_x = some demonstration has x = q,
                          cue_x_label_corrupted / cue_x_label_intact its label; has_cue_row is set to has_cue_x for these
                          rows. rng.sample draws the six demonstration x and q without replacement, so has_cue_x is
                          False by construction (counted, not assumed)
    context_intact        every complete context row of the intact prompt (blocks ";", rows "|"), labels_corrupted the
                          last cells of the same rows in the corrupted prompt, so every flag can be recomputed from the CSV
    seen_as_shot          replayed (and checked against items.csv.gz); full_correct is copied from items.csv.gz (model)
    replay                "seed" (stats_eval.py: fixed by the seeds) or "seed+mean_loop" (transplant2.py, see below)
Replays (same seeds and the same order of random draws as the original scripts; any mismatch stops the script)
  stats_eval.py   rebuild_v1 (rule_fv.py seed 0) and rebuild_v2 (prog_succ.py seed 1) exactly as in stats_eval.py; their
                  first test prompts must equal every scale's v1_K2 / v2_prog_succ config.json examples. Then the held-out
                  loop with the scale's meta.json (seed 1000, n_rule, n_prog) and its own v1 target list (= summary.json
                  "extracted"; 7B has no arithmetic vector, so its copy and v2 items come from a shifted stream). Every
                  (task, target, item) key of the scale's items.csv.gz must be replayed with the same matrix, answer and
                  seen_as_shot, and no other key.
  transplant2.py  seed 3, K = 2, n = 100, n_mean = 100. Before the items, the progression-mean loop draws d-consistent
                  prompts until the model has answered n_mean per d correctly; the number of wrong answers was not saved,
                  so the seed alone does not fix the generator state at the d3 pool. Every draw in rpm_gen and
                  transplant2.py goes through getrandbits(k <= 32) (randint, choice, sample, shuffle), one 32-bit
                  Mersenne Twister word each, so that state is the seed's state advanced by the number of words the loop
                  drew. The script replays the loop for every combination of wrong answers per d (up to MAX_WRONG per d,
                  memoised on the word offset, since different combinations that land on the same offset give the same
                  state), checks each end state against the seed's state advanced word by word, replays the items from
                  every reachable end state in increasing order, and takes the first one whose 100 items equal
                  items.json (matrix, d, both answers, all three prompts). transplant_items.csv must agree.
                  Independently, a word-by-word scan from the all-correct offset finds the first offset that reproduces
                  all 100 items (it may sit a few words before the reachable one: two offsets can lead to the same items).
  Per item, the parsed intact and corrupted prompts must have the rows of the replayed shots / query matrix, the same
  leading cells, last cells that are a permutation of each other, and no corrupted row that obeys the rule.
usage: python -I -B p7/cue_flags.py [results dir] [out dir]   (defaults: ../results, ../stats/p7)
"""
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import rpm_gen as G  # noqa: E402

import pandas as pd  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "stats", "p7")
SRVA = os.path.join(RES, "srvA_1108")
SIZES = ["3B", "7B", "14B", "32B"]
TDIR = {"3B": "v2_transplant", "7B": os.path.join("Qwen2.5-7B", "v2_transplant"),
        "14B": os.path.join("Qwen2.5-14B", "v2_transplant"), "32B": os.path.join("Qwen2.5-32B", "v2_transplant")}
K = 2
DS = [-2, -1, 1, 2]
ALL = G.RULES + ["copy"]
V1_ORDER = G.RULES + ["copy"]
V2_ORDER = [f"prog:{d:+d}" for d in DS] + [f"plus:{k:+d}" for k in DS]
MAX_WRONG = 25               # transplant mean loop: wrong answers per d tried
MAX_EXTRA_WORDS = 4000       # ... and words beyond the all-correct count (~78 words per extra prompt)
key = lambda m: tuple(map(tuple, m))
mstr = lambda m: "|".join("".join(map(str, r)) for r in m)
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
t0 = time.time()
CHECKS = []                  # (section, message) of every passed check
ITEM_CHECKS = Counter()      # per-item check name -> number of items that passed it


def log(m):
    print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)


def check(cond, msg, section):
    if not cond:
        raise SystemExit(f"STOP: replay check failed ({section}): {msg}")
    CHECKS.append((section, msg))


def check_item(cond, name, label):
    if not cond:
        raise SystemExit(f"STOP: replay check failed for {label}: {name}")
    ITEM_CHECKS[name] += 1


# ---------- prompt parsing ----------
def fmt(rows, query, nb):
    blocks = [[] for _ in range(nb)]
    for b, _, cells in rows:
        blocks[b].append(G.fmt_row(cells))
    blocks[-1].append(G.fmt_row(query) + " [")
    return "\n\n".join("\n".join(x) for x in blocks)


def parse(prompt):
    """Prompt string -> (rows, query, n_blocks): rows = [(block, row, cells)] of every complete context row in prompt
    order; query = the cells of the last line (before its open bracket). The prompt must round-trip through G.fmt_row."""
    blocks = prompt.split("\n\n")
    rows, query = [], None
    for b, blk in enumerate(blocks):
        lines = blk.split("\n")
        for j, line in enumerate(lines):
            toks = line.split(" ")
            last = b == len(blocks) - 1 and j == len(lines) - 1
            if last:
                if toks[-1] != "[":
                    raise SystemExit(f"STOP: prompt does not end with an open cell: {prompt!r}")
                toks = toks[:-1]
            if not toks or not all(len(t) == 3 and t[0] == "[" and t[2] == "]" and t[1].isdigit() for t in toks):
                raise SystemExit(f"STOP: cannot parse prompt line {line!r}")
            cells = [int(t[1]) for t in toks]
            if last:
                query = cells
            else:
                rows.append((b, j, cells))
    if fmt(rows, query, len(blocks)) != prompt:
        raise SystemExit(f"STOP: prompt does not round-trip: {prompt!r}")
    return rows, query, len(blocks)


def cue_flags(full, cor, want_rows, want_query, obeys, answer, label, alt=None, plus=False):
    """Flags of one item from its intact and corrupted prompt strings, with the structural checks.
    want_rows: the intact prompt's context rows as replayed [(block, row, cells)]; obeys(block, cells) -> the row obeys
    the item's rule (corrupt_rows guarantees that no corrupted row does)."""
    rf, qf, nb = parse(full)
    rc, qc, nbc = parse(cor)
    n = len(qf)
    check_item(rf == want_rows and qf == want_query, "intact prompt = replayed shots / demonstrations + query matrix", label)
    check_item(nbc == nb and qc == qf and [(b, j, c[:n]) for b, j, c in rc] == [(b, j, c[:n]) for b, j, c in rf],
               "corrupted prompt keeps every row's leading cells and the query", label)
    check_item(sorted(c[n] for *_, c in rc) == sorted(c[n] for *_, c in rf),
               "corrupted last cells are a permutation of the intact ones", label)
    check_item(not any(obeys(b, c) for b, _, c in rc), "no corrupted context row obeys the rule", label)
    ci = [i for i, (_, _, c) in enumerate(rf) if c[:n] == qf]
    cc = [i for i, (_, _, c) in enumerate(rc) if c[:n] == qc]
    check_item(ci == cc, "same cue rows in the intact and the corrupted prompt", label)
    loc = (lambda b, j: f"demo{j + 1}") if plus else (lambda b, j: f"shot{b + 1}:row{j + 1}" if b < nb - 1 else f"query:row{j + 1}")
    vc, vi = [rc[i][2][n] for i in cc], [rf[i][2][n] for i in ci]
    out = {"has_cue_row": bool(cc), "has_cue_row_intact": bool(ci), "n_cue_rows": len(cc),
           "cue_where": ";".join(loc(rf[i][0], rf[i][1]) for i in ci),
           "cue_value_corrupted": "/".join(map(str, vc)), "cue_value_intact": "/".join(map(str, vi)),
           "cue_corrupted_is_answer": answer in vc, "cue_intact_is_answer": answer in vi,
           "context_intact": ";".join("|".join("".join(map(str, c)) for b2, _, c in rf if b2 == b) for b in range(nb)),
           "labels_corrupted": "".join(str(c[n]) for *_, c in rc)}
    if alt is not None:
        out["cue_corrupted_is_alt"], out["cue_intact_is_alt"] = alt in vc, alt in vi
    return out


def matrix_item_flags(full, cor, m, shots, rule, label, alt=None):
    blocks = [list(map(list, s)) for s in shots] + [list(map(list, m[:2]))]
    want = [(b, j, r) for b, blk in enumerate(blocks) for j, r in enumerate(blk)]
    sets = [set(blk[0]) for blk in blocks]                    # corrupt_rows: the set of each original block's first row
    return cue_flags(full, cor, want, list(m[2][:2]), lambda b, c: G.row_obeys(rule, c, sets[b]), m[2][2], label, alt=alt)


# ---------- 1. stats_eval.py: rebuild of the original splits (no model) ----------
def rebuild_v1(seed=0, n=(("train", 200), ("valid", 120), ("test", 200))):
    """stats_eval.py rebuild_v1, same draws (its `valid` list draws nothing and is left out)."""
    rng = random.Random(seed)
    new_item = lambda r: G.gen_copy_item(rng) if r == "copy" else G.gen_item(r, rng)
    shot = lambda r: G.gen_copy_item(rng)["matrix"] if r == "copy" else G.gen_matrix(r, rng)
    pool = {r: [shot(r) for _ in range(300)] for r in ALL}
    used, first = {}, {}
    for r in ALL:
        q, s = set(), set()
        for split, m in n:
            for i in range(m):
                it = new_item(r)
                shots = rng.sample(pool[r], K)
                pr = [G.build_prompt(it, shots, v, rng) for v in ("full", "corrupted", "zero")]
                if split == "test" and i == 0:
                    first[r] = pr
                if split != "test":
                    q.add(key(it["matrix"]))
                    s.update(key(x) for x in shots)
        used[r] = (q, s)
    return used, first


def rebuild_v2(seed=1, n_tr=120, n_va=80, n_te=120):
    """stats_eval.py rebuild_v2, same draws."""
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

    used, first = {}, {}
    for d in DS:
        q, s = set(), set()
        for split, m in (("train", n_tr), ("valid", n_va), ("test", n_te)):
            for i in range(m):
                it = prog_item(d)
                shots = [prog_matrix(d) for _ in range(K)]
                pr = [G.build_prompt(dict(it, d=d), shots, v, rng) for v in ("full", "corrupted", "zero")]
                if split == "test" and i == 0:
                    first[f"prog:{d:+d}"] = pr
                if split != "test":
                    q.add(key(it["matrix"]))
                    s.update(key(x) for x in shots)
        used[d] = (q, s)
    return used, first


# ---------- 2. stats_eval.py: the held-out items (same draws, no model) ----------
def replay_heldout(v1_targets, seed, n_rule, n_prog, parts, used1, used2):
    """stats_eval.py's held-out generation: every evaluated item with its shots and its full / corrupted prompts."""
    rng = random.Random(seed)
    out = []
    for r in v1_targets * ("v1" in parts):
        excl_q, shots_seen = used1[r]
        new_item = (lambda: G.gen_copy_item(rng)) if r == "copy" else (lambda r=r: G.gen_item(r, rng))
        shot_m = (lambda: G.gen_copy_item(rng)["matrix"]) if r == "copy" else (lambda r=r: G.gen_matrix(r, rng))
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
        for n, it in enumerate(test):
            shots = []
            while len(shots) < K:
                m = shot_m()
                if key(m) != key(it["matrix"]):
                    shots.append(m)
            full, cor = G.build_prompt(it, shots, "full", rng), G.build_prompt(it, shots, "corrupted", rng)
            if cor is None:
                continue
            out.append({"task": "v1", "target": r, "item": n, "matrix": it["matrix"], "answer": it["answer"], "rule": it["rule"],
                        "shots": shots, "full": full, "cor": cor, "seen_as_shot": key(it["matrix"]) in shots_seen})
    if "v2" in parts:
        def prog_matrix(d):
            while True:
                m = G.gen_matrix("progression", rng)
                if m[0][1] - m[0][0] == d:
                    return m

        for d in DS:
            excl_q, shots_seen = used2[d]
            test, seen = [], set()
            for _ in range(20000):
                if len(test) >= n_prog:
                    break
                it = G.make_item("progression", prog_matrix(d))
                if it is None:
                    continue
                k_ = key(it["matrix"])
                if k_ in excl_q or k_ in seen:
                    continue
                seen.add(k_)
                test.append(it)
            for n, it in enumerate(test):
                shots = []
                while len(shots) < K:
                    m = prog_matrix(d)
                    if key(m) != key(it["matrix"]):
                        shots.append(m)
                full, cor = G.build_prompt(it, shots, "full", rng), G.build_prompt(it, shots, "corrupted", rng)
                if cor is None:
                    continue
                out.append({"task": "v2", "target": f"prog:{d:+d}", "item": n, "matrix": it["matrix"], "answer": it["answer"],
                            "rule": "progression", "shots": shots, "full": full, "cor": cor, "seen_as_shot": key(it["matrix"]) in shots_seen})
        for k in DS:
            xs = [x for x in range(G.LO, G.HI + 1) if G.ok(x + k)]
            for n in range(n_prog):
                pick = rng.sample(xs, 7)
                rws, q = [[x, x + k] for x in pick[:-1]], pick[-1]
                labs = None
                for _ in range(1000):
                    lb = [r_[1] for r_ in rws]
                    rng.shuffle(lb)
                    if all(x + k != y for (x, _), y in zip(rws, lb)):
                        labs = lb
                        break
                if labs is None:
                    continue
                full = "\n".join(G.fmt_row(r_) for r_ in rws) + f"\n[{q}] ["
                cor = "\n".join(G.fmt_row([x, y]) for (x, _), y in zip(rws, labs)) + f"\n[{q}] ["
                out.append({"task": "v2", "target": f"plus:{k:+d}", "item": n, "matrix": [[q, q + k]], "answer": q + k, "rule": "plus",
                            "k": k, "rws": rws, "labs": labs, "q": q, "full": full, "cor": cor, "seen_as_shot": False})
    return out


def heldout_row(s, e):
    lab = f"{s} {e['task']} {e['target']} item {e['item']}"
    base = {"source": "stats_eval", "scale": s, "task": e["task"], "target": e["target"], "item": e["item"],
            "matrix": mstr(e["matrix"]), "answer": e["answer"], "alt_answer": None, "d": None, "k": None,
            "seen_as_shot": e["seen_as_shot"]}
    if e["rule"] == "plus":
        k, q = e["k"], e["q"]
        want = [(0, j, list(r)) for j, r in enumerate(e["rws"])]
        f = cue_flags(e["full"], e["cor"], want, [q], lambda b, c: c[0] + k == c[1], e["answer"], lab, plus=True)
        check_item([c for c in f["labels_corrupted"]] == [str(y) for y in e["labs"]], "+k corrupted labels = replayed labels", lab)
        base["k"] = k
        f.update({"has_cue_x": f["has_cue_row"], "cue_x_label_corrupted": f["cue_value_corrupted"],
                  "cue_x_label_intact": f["cue_value_intact"]})
    else:
        m = e["matrix"]
        f = matrix_item_flags(e["full"], e["cor"], m, e["shots"], e["rule"], lab)
        if e["rule"] == "progression":
            base["d"] = m[0][1] - m[0][0]
    base.update(f)
    base["replay"] = "seed"
    return base


# ---------- 3. transplant2.py ----------
class WordRandom(random.Random):
    """random.Random that counts the 32-bit words it draws: every draw in rpm_gen and transplant2.py goes through
    getrandbits(k <= 32), one Mersenne Twister word (randint / choice / sample / shuffle -> _randbelow)."""

    def __init__(self, x=None):
        self.words = 0
        super().__init__(x)

    def getrandbits(self, k):
        if k > 32:
            raise SystemExit("STOP: a draw of more than 32 bits; the one-word-per-draw model does not hold")
        self.words += 1
        return super().getrandbits(k)

    def random(self):
        raise SystemExit("STOP: random() was called; the one-word-per-draw model does not hold")


def advanced(seed, w):
    r = random.Random(seed)
    for _ in range(w):
        r.getrandbits(32)
    return r.getstate()


def mean_loop_ends(seed, n_mean, max_words):
    """End states of transplant2.py's progression-mean loop for every combination of wrong answers per d (at most
    MAX_WRONG per d, at most max_words words): {word offset: [state, number of combinations, fewest wrong answers in
    total, the combinations (wrong_-2, wrong_-1, wrong_+1, wrong_+2) with that fewest number]}.
    A prompt the model answers wrongly costs one more valid item (and its K shots) of that d; the draws do not depend
    on which prompts were wrong. Memoised on (d, offset): the state depends only on the number of words drawn."""
    memo = {}

    def children(j, state, off):
        if (j, off) in memo:
            return memo[(j, off)]
        d = DS[j]
        r = WordRandom()
        r.setstate(state)

        def prog_matrix():
            while True:
                m = G.gen_matrix("progression", r)
                if m[0][1] - m[0][0] == d:
                    return m

        out, cnt = [], 0
        while True:
            it = G.make_item("progression", prog_matrix())
            if it is None:
                continue
            G.build_prompt(it, [prog_matrix() for _ in range(K)], "full", r)
            cnt += 1
            if off + r.words > max_words or cnt - n_mean > MAX_WRONG:
                break
            if cnt >= n_mean:
                out.append((cnt - n_mean, r.getstate(), off + r.words))
        memo[(j, off)] = out
        return out

    ends = {}

    def rec(j, state, off, wrong):
        for e, st, o in children(j, state, off):
            if j == len(DS) - 1:
                w = tuple(wrong + [e])
                x = ends.setdefault(o, [st, 0, None, []])
                x[1] += 1
                if x[2] is None or sum(w) < x[2]:
                    x[2], x[3] = sum(w), [w]
                elif sum(w) == x[2]:
                    x[3].append(w)
            else:
                rec(j + 1, st, o, wrong + [e])

    rec(0, random.Random(seed).getstate(), 0, [])
    return ends, len(memo)


def transplant_items(rng, n):
    """transplant2.py after the progression means, same draws: d3 pool, then the ambiguous items and their prompts."""
    d3pool = [G.gen_matrix("distribute_three", rng) for _ in range(300)]
    items = []
    while len(items) < n:
        it = G.gen_ambiguous("distribute_three", "progression", rng)
        q = it["matrix"][2]
        it["d"] = q[1] - q[0]
        shots = rng.sample(d3pool, K)
        it["ctx"] = {"corrupted": G.build_prompt(it, shots, "corrupted", rng),
                     "full_K0": G.build_prompt(it, [], "full", rng),
                     f"full_K{K}": G.build_prompt(it, shots, "full", rng)}
        if it["ctx"]["corrupted"] is None:
            continue
        it["a_d3"], it["a_pr"] = it["answer"], it["preds"]["progression"]
        it["shots"] = shots
        items.append(it)
    return items


def same_item(a, b):
    return all(a[k] == b[k] for k in ("matrix", "d", "a_d3", "a_pr", "ctx"))


def reproduces(state, stored):
    wk = random.Random()
    wk.setstate(state)
    if not same_item(transplant_items(wk, 1)[0], stored[0]):
        return False
    wk.setstate(state)
    return all(same_item(a, b) for a, b in zip(transplant_items(wk, len(stored)), stored))


# ======================================================================================================================
os.makedirs(OUT, exist_ok=True)
rows = []

# ---------- stats_eval: rebuilds and their checks ----------
used1, first1 = rebuild_v1()
used2, first2 = rebuild_v2()
log("rebuilt rule_fv.py seed 0 and prog_succ.py seed 1 train / valid data")
for s in SIZES:
    d1 = os.path.join(SRVA, f"Qwen2.5-{s}")
    c1 = json.load(open(os.path.join(d1, "v1_K2", "config.json")))
    a = c1["args"]
    check((a["seed"], a["K"], a["n_train"], a["n_valid"], a["n_test"]) == (0, K, 200, 120, 200),
          f"{s}: v1_K2 config args = the values stats_eval.py's rebuild_v1 hard-codes (seed 0, K 2, 200/120/200)", "rebuild")
    check(all(first1[r] == [c1["example"][r][v] for v in ("full", "corrupted", "zero")] for r in ALL),
          f"{s}: rebuilt first test prompts (full, corrupted, zero) = v1_K2/config.json examples, all 5 rules", "rebuild")
    c2 = json.load(open(os.path.join(d1, "v2_prog_succ", "config.json")))
    a = c2["args"]
    check((a["seed"], a["K"], a["n_train"], a["n_valid"], a["n_test"]) == (1, K, 120, 80, 120),
          f"{s}: v2_prog_succ config args = rebuild_v2's hard-coded values (seed 1, K 2, 120/80/120)", "rebuild")
    check(all(first2[t] == [c2["example"][t][v] for v in ("full", "corrupted", "zero")] for t in first2),
          f"{s}: rebuilt first test prompts = v2_prog_succ/config.json examples, prog:-2/-1/+1/+2", "rebuild")

# ---------- stats_eval: held-out replay per scale, checked against items.csv.gz ----------
HELD, HSTAT, REPLAY_CACHE = {}, {}, {}
for s in SIZES:
    d1 = os.path.join(SRVA, f"Qwen2.5-{s}")
    meta = json.load(open(os.path.join(d1, "stats_eval", "meta.json")))
    summ = json.load(open(os.path.join(d1, "v1_K2", "summary.json")))
    ma = meta["args"]
    parts = tuple(ma.get("only", "v1,v2").split(","))
    targets = [x["target"] for x in meta["items"] if x["task"] == "v1"]
    expect = [r for r in G.RULES if r in summ["extracted"]] + (["copy"] if "copy" in summ["extracted"] else [])
    check(targets == expect, f"{s}: v1 targets of meta.json {targets} = summary.json extracted rules (+copy), the loop order of stats_eval.py", "heldout")
    ck = (tuple(targets), ma["seed"], ma["n_rule"], ma["n_prog"], parts)
    if ck not in REPLAY_CACHE:
        REPLAY_CACHE[ck] = replay_heldout(targets, ma["seed"], ma["n_rule"], ma["n_prog"], parts, used1, used2)
    rep = REPLAY_CACHE[ck]
    df = pd.read_csv(os.path.join(d1, "stats_eval", "items.csv.gz"),
                     usecols=["task", "target", "item", "cond", "answer", "matrix", "full_correct", "seen_as_shot"], dtype={"matrix": str})
    g = df.groupby(["task", "target", "item"])
    cols = ["matrix", "answer", "full_correct", "seen_as_shot"]
    check(bool((g[cols].nunique() == 1).all().all()), f"{s}: matrix, answer, full_correct, seen_as_shot constant over the "
          f"{len(df)} rows (item x condition) of items.csv.gz within each item", "heldout")
    st = g[cols].first()
    rk = [(e["task"], e["target"], e["item"]) for e in rep]
    check(len(set(rk)) == len(rk) and set(rk) == set(st.index),
          f"{s}: replayed item keys = items.csv.gz item keys ({len(rk)} = {len(st)}; none missing, none extra)", "heldout")
    nm = sum(mstr(e["matrix"]) == st.loc[k_, "matrix"] for e, k_ in zip(rep, rk))
    na = sum(int(e["answer"]) == int(st.loc[k_, "answer"]) for e, k_ in zip(rep, rk))
    nsh = sum(bool(e["seen_as_shot"]) == bool(st.loc[k_, "seen_as_shot"]) for e, k_ in zip(rep, rk))
    check(nm == na == nsh == len(rk), f"{s}: matrix {nm}/{len(rk)}, answer {na}/{len(rk)}, seen_as_shot {nsh}/{len(rk)} equal to items.csv.gz", "heldout")
    HSTAT[s] = {"n_rows": len(df), "n_items": len(rk), "targets": targets, "meta": (ma["seed"], ma["n_rule"], ma["n_prog"], parts),
                "by_target": dict(Counter((x[0], x[1]) for x in rk))}
    for e, k_ in zip(rep, rk):
        r_ = heldout_row(s, e)
        r_["full_correct"] = bool(st.loc[k_, "full_correct"])
        r_["sha_prompts"] = sha(e["full"] + "\x00" + e["cor"])
        rows.append(r_)
    HELD[s] = rep
    log(f"{s}: stats_eval replay matches items.csv.gz ({len(rk)} items)")

# ---------- transplant ----------
TSTAT = {}
ends_cache = {}
for s in SIZES:
    d_ = os.path.join(RES, TDIR[s])
    stored = json.load(open(os.path.join(d_, "items.json")))["items"]
    args = json.load(open(os.path.join(d_, "args.json")))
    if "note" in args:                        # 3B: args.json was written afterwards, as a note on the defaults
        ok_args = "K=2 seed=3 n=100 n_mean=100" in args["note"]
        targs = {"K": 2, "seed": 3, "n": 100, "n_mean": 100}
    else:
        targs = {k: args[k] for k in ("K", "seed", "n", "n_mean")}
        ok_args = True
    check(ok_args and targs == {"K": K, "seed": 3, "n": 100, "n_mean": 100} and len(stored) == 100,
          f"{s}: transplant2.py args K=2 seed=3 n=100 n_mean=100 ({'note in args.json' if 'note' in args else 'args.json'}), 100 items in items.json", "transplant")
    seed, n_mean = targs["seed"], targs["n_mean"]
    if (seed, n_mean) not in ends_cache:
        r0 = WordRandom(seed)
        for d in DS:                          # all-correct mean loop: n_mean valid items per d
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
        ends, n_nodes = mean_loop_ends(seed, n_mean, w_all + MAX_EXTRA_WORDS)
        cur, pos, n_state_ok = random.Random(seed), 0, 0
        for o in sorted(ends):                # seed state advanced word by word to each end offset
            while pos < o:
                cur.getrandbits(32)
                pos += 1
            n_state_ok += cur.getstate() == ends[o][0]
        check(n_state_ok == len(ends), f"seed {seed}: the end state of every replayed mean-loop path equals the seed state "
              f"advanced by its word count ({n_state_ok}/{len(ends)} end offsets; one word per draw)", "transplant")
        check(w_all in ends and ends[w_all][2] == 0, f"seed {seed}: the all-correct path ends at {w_all} words", "transplant")
        ends_cache[(seed, n_mean)] = (w_all, ends, n_nodes)
    w_all, ends, n_nodes = ends_cache[(seed, n_mean)]
    found = None
    for o in sorted(ends):
        if reproduces(ends[o][0], stored):
            found = o
            break
    check(found is not None, f"{s}: some reachable end state of the mean loop (<= {MAX_WRONG} wrong per d, <= {MAX_EXTRA_WORDS} extra words; "
          f"{len(ends)} offsets) reproduces all 100 items of items.json", "transplant")
    # independent of the mean-loop model: first offset, word by word, that reproduces all 100 items
    scan0 = min(w_all, found)
    cur = random.Random()
    cur.setstate(advanced(seed, scan0))
    first_w = None
    for w in range(scan0, found + 1):
        if reproduces(cur.getstate(), stored):
            first_w = w
            break
        cur.getrandbits(32)
    check(first_w is not None, f"{s}: word-by-word scan finds an offset reproducing all items (at or before {found})", "transplant")
    wk = random.Random()
    wk.setstate(ends[found][0])
    items = transplant_items(wk, 100)
    nmatch = sum(same_item(a, b) for a, b in zip(items, stored))
    nprom = sum(a["ctx"][c] == b["ctx"][c] for a, b in zip(items, stored) for c in ("corrupted", "full_K0", f"full_K{K}"))
    check(nmatch == 100 and nprom == 300, f"{s}: 100/100 items equal items.json (matrix, d, a_d3, a_pr), {nprom}/300 prompt strings identical", "transplant")
    t = pd.read_csv(os.path.join(d_, "transplant_items.csv"))
    tt = t.groupby("item")[["d", "a_dist3", "a_prog"]].nunique()
    tf = t.groupby("item")[["d", "a_dist3", "a_prog"]].first()
    ok_t = (sorted(t.item.unique()) == list(range(100)) and bool((tt == 1).all().all())
            and all((int(tf.loc[i, "d"]), int(tf.loc[i, "a_dist3"]), int(tf.loc[i, "a_prog"])) == (it["d"], it["a_d3"], it["a_pr"])
                    for i, it in enumerate(items)))
    check(ok_t, f"{s}: transplant_items.csv ({len(t)} rows) has items 0-99 with the replayed d, a_dist3, a_prog", "transplant")
    _, n_pat, min_wrong, pats = ends[found]
    TSTAT[s] = {"w_all": w_all, "found": found, "extra_words": found - w_all, "first_w": first_w, "n_patterns": n_pat,
                "min_wrong": min_wrong, "patterns": sorted(pats), "n_offsets": len(ends), "n_nodes": n_nodes}
    for n, it in enumerate(items):
        lab = f"{s} transplant item {n}"
        m = it["matrix"]
        f = matrix_item_flags(it["ctx"][f"full_K{K}"], it["ctx"]["corrupted"], m, it["shots"], "distribute_three", lab, alt=it["a_pr"])
        r0_, q0_, nb0 = parse(it["ctx"]["full_K0"])
        check_item(r0_ == [(0, j, list(r)) for j, r in enumerate(m[:2])] and q0_ == list(m[2][:2]) and nb0 == 1,
                   "full_K0 prompt = the query matrix alone", lab)
        row = {"source": "transplant", "scale": s, "task": "transplant", "target": "dist3|prog", "item": n,
               "matrix": mstr(m), "answer": it["a_d3"], "alt_answer": it["a_pr"], "d": it["d"], "k": None,
               "seen_as_shot": None, "full_correct": None}
        row.update(f)
        row["has_cue_row_K0"] = any(c[:2] == q0_ for *_, c in r0_)
        row["replay"] = "seed+mean_loop"
        row["sha_prompts"] = sha(it["ctx"][f"full_K{K}"] + "\x00" + it["ctx"]["corrupted"])
        rows.append(row)
    log(f"{s}: transplant replay matches items.json (mean loop ends at {found} words = all-correct + {found - w_all}; "
        f"{n_pat} wrong-answer combinations reach it, fewest wrong {min_wrong}: {sorted(pats)}; first reproducing word offset {first_w})")

# ---------- output table ----------
COLS = ["source", "scale", "task", "target", "item", "matrix", "answer", "alt_answer", "d", "k", "seen_as_shot", "full_correct",
        "has_cue_row", "has_cue_row_intact", "n_cue_rows", "cue_where", "cue_value_corrupted", "cue_value_intact",
        "cue_corrupted_is_answer", "cue_intact_is_answer", "cue_corrupted_is_alt", "cue_intact_is_alt", "has_cue_row_K0",
        "has_cue_x", "cue_x_label_corrupted", "cue_x_label_intact", "context_intact", "labels_corrupted", "replay"]
D = pd.DataFrame(rows)
for c in ("d", "k", "alt_answer"):
    D[c] = D[c].astype("Int64")
torder = {t: i for i, t in enumerate(V1_ORDER + V2_ORDER + ["dist3|prog"])}
D["_s"], D["_t"] = D.source.map({"stats_eval": 0, "transplant": 1}), D.target.map(torder)
D["_z"] = D.scale.map({s: i for i, s in enumerate(SIZES)})
D = D.sort_values(["_s", "_z", "task", "_t", "item"]).reset_index(drop=True)
check(not D.duplicated(["source", "scale", "task", "target", "item"]).any(), "one CSV row per (source, scale, task, target, item)", "output")
check(bool((D.has_cue_row == D.has_cue_row_intact).all()), f"has_cue_row = has_cue_row_intact in all {len(D)} rows", "output")
D[COLS].to_csv(os.path.join(OUT, "cue_flags.csv"), index=False)
log(f"wrote cue_flags.csv ({len(D)} rows)")

# ======================================================================================================================
# markdown (every number and every factual sentence below is computed from D, HSTAT, TSTAT)
S = D[D.source == "stats_eval"]
T = D[D.source == "transplant"]
pct = lambda k, n: f"{100 * k / n:.0f}%" if n else "–"
cell = lambda k, n: f"{k}/{n}（{pct(k, n)}）" if n else "–"
TLAB = {"distribute_three": "dist3"}


def tname(task, target):
    if target == "prog:*":
        return "v2 progression 合计"
    if target == "plus:*":
        return "v2 +k 合计"
    return f"{task} {TLAB.get(target, target)}"


def sel(df, task, target):
    if target.endswith(":*"):
        return df[(df.task == task) & df.target.str.startswith(target[:-1])]
    return df[(df.task == task) & (df.target == target)]


def ok_only(df):
    return df[df.full_correct.astype(bool)]


def rng_txt(pairs):
    """'a/n (p%)' if all scales agree, else the range of shares."""
    if len(set(pairs)) == 1:
        return cell(*pairs[0])
    ps = [100 * k / n for k, n in pairs]
    return f"{min(ps):.0f}–{max(ps):.0f}%（" + " / ".join(f"{k}/{n}" for k, n in pairs) + "）"


ALL_T = [("v1", t) for t in V1_ORDER] + [("v2", t) for t in V2_ORDER]
ident = {}                                   # (task, target) -> groups of scales whose prompts are identical item by item
for task, target in ALL_T:
    groups = {}
    for s in SIZES:
        x = sel(S[S.scale == s], task, target)
        if len(x):
            groups.setdefault(sha("".join(f"{i}:{h};" for i, h in zip(x.item, x.sha_prompts))), []).append(s)
    ident[(task, target)] = list(groups.values())
def ident_phrase(gr):
    if len(gr) == 1:
        miss = [s for s in SIZES if s not in gr[0]]
        return "四个规模相同" if not miss else "、".join(gr[0]) + f" 相同（{'、'.join(miss)} 没有这一项）"
    big = max(gr, key=len)
    return "、".join(big) + " 相同，" + "、".join(s for g in gr if g is not big for s in g) + " 是另一批"


pattern = {}
for tt, gr in ident.items():
    pattern.setdefault(ident_phrase(gr), []).append(tname(*tt))
ident_txt = "；".join(f"{'、'.join(v)}：{k}" for k, v in pattern.items())
same_14_32 = TSTAT["14B"]["found"] == TSTAT["32B"]["found"] and \
    bool((T[T.scale == "14B"].context_intact.values == T[T.scale == "32B"].context_intact.values).all()) and \
    bool((T[T.scale == "14B"].labels_corrupted.values == T[T.scale == "32B"].labels_corrupted.values).all())
uniq = S.drop_duplicates(["task", "target", "item", "sha_prompts"])          # distinct prompts over the four scales
n_query_cue = int(D.cue_where.fillna("").str.contains("query").sum())
n_plus_x = int(S[S.target.str.startswith("plus")].has_cue_x.astype(bool).sum())
n_plus_all = int(S.target.str.startswith("plus").sum())


def cue_kind(task, target):
    c = sel(uniq, task, target)
    c = c[c.has_cue_row]
    return len(c), int(c.cue_corrupted_is_answer.sum()), int(c.cue_intact_is_answer.sum())


kinds = {tt: cue_kind(*tt) for tt in [("v1", t) for t in V1_ORDER] + [("v2", "prog:*")]}
md = []
A = md.append
nS = {s: int((S.scale == s).sum()) for s in SIZES}
A("# 提示里的“线索行”（P7 cue_flags，11/09）\n")
A("线索行：上下文（K=2 个示例矩阵，加查询矩阵的前两行）里有一行的前两格和查询行的前两格 (q0, q1) 相同。"
  "打乱版提示只把所有上下文行的第三格互相换位，直到没有一行符合规则，前两格不动，所以这一行在打乱版里挨着查询行的模式写着一个错答案（P1 复查发现模型会照抄它）。"
  "+k 任务（示例行 [x] [x+k]，查询 [q] [）里对应的是 x = q 的示例行。这里按原脚本的种子和抽样顺序重放出题，逐题标出线索行，"
  "结果在 `cue_flags.csv`（每题一行），不需要模型。\n")

# ---- headline ----
A("## 要点\n")
hl = []
hl.append(f"1. 重放和存下的数据逐题一致。留出题：四个规模 `items.csv.gz` 里的每道题（3B / 7B / 14B / 32B 分别 "
          + " / ".join(str(nS[s]) for s in SIZES) + " 题）都重放出来了，题号集合相同，矩阵、答案、seen_as_shot 全部相同。"
          "规则移植：每个规模 100 题，题目矩阵、d、两个答案和三种提示（打乱、K=0、K=2）逐字相同。没有标成 unknown 的题。")
f1 = []
for t in ("constant", "progression", "distribute_three"):
    pairs = [(int(ok_only(sel(S[S.scale == s], "v1", t)).has_cue_row.sum()), len(ok_only(sel(S[S.scale == s], "v1", t)))) for s in SIZES]
    f1.append(f"{TLAB.get(t, t)} {rng_txt(pairs)}")
hl.append("2. F1 用的 v1 留出题（打乱上下文，只算完整上下文答对的题），带线索行的比例（四个规模）：" + "，".join(f1) + "。"
          "v1 的示例矩阵按规则随机抽：constant 的示例行是 [v] [v] [v]，两个示例里只要有一个用到 q0 就有线索行；"
          "progression 的线索行只能来自和查询同 d 的示例。")
f2 = [(int(ok_only(sel(S[S.scale == s], "v2", "prog:*")).has_cue_row.sum()), len(ok_only(sel(S[S.scale == s], "v2", "prog:*")))) for s in SIZES]
pk = [(int(ok_only(sel(S[S.scale == s], "v2", "plus:*")).has_cue_row.sum()), len(ok_only(sel(S[S.scale == s], "v2", "plus:*")))) for s in SIZES]
hl.append(f"3. F2 用的 v2 progression 留出题（示例矩阵和查询同 d，四个 d 合并，答对的题）：" + " / ".join(cell(*p) for p in f2)
          + "（3B / 7B / 14B / 32B）带线索行。+k 任务 " + " / ".join(f"{k}/{n}" for k, n in pk)
          + f"：6 个示例的 x 和 q 是 `rng.sample(xs, 7)` 一次不放回抽出的，x = q 的示例行不会出现（全部 {n_plus_all} 道 +k 题里 {n_plus_x} 道）。")
hl.append("4. 规则移植（表 A）：K=2 的提示（打乱和完整用同一对示例）里带线索行的题 "
          + "，".join(f"{s} {int(T[T.scale == s].has_cue_row.sum())}/100" for s in SIZES)
          + f"；K=0 的提示只有查询矩阵，{int(T.has_cue_row_K0.astype(bool).sum())}/400。"
          + ("14B 和 32B 是同一批题。" if same_14_32 else ""))
wrong = [f"{tname(*tt)} {k[1]}/{k[0]}" for tt, k in kinds.items() if k[1]]
right = [f"{tname(*tt)} {k[2]}/{k[0]}" for tt, k in kinds.items()]
hl.append(f"5. 线索行全在示例矩阵里，查询矩阵自己的两行一次也没有（{n_query_cue} 次；`make_item`、`gen_copy_item` 不允许查询行和上下文行前两格相同）。"
          "按四个规模里不同的提示数，线索行第三格在完整版里就是本题答案的：" + "，".join(right) + "；"
          "在打乱版里还是本题答案的：" + ("，".join(wrong) if wrong else "没有") + "，其余都是错答案。"
          + ("dist3 的线索行多数来自另一组数的拉丁方，所以完整版里那一格也大多不是本题答案。"
             if 2 * kinds[("v1", "distribute_three")][2] < kinds[("v1", "distribute_three")][0] else ""))
ar_s = [s for s in SIZES if len(sel(S[S.scale == s], "v1", "arithmetic"))]
ar = {s: sel(S[S.scale == s], "v1", "arithmetic") for s in ar_s}
fc = lambda y: (int(y.full_correct.astype(bool).sum()), len(y))
F12 = [("v1", "constant"), ("v1", "progression"), ("v1", "distribute_three"), ("v2", "prog:*"), ("v2", "plus:*")]
gap = max(abs(sel(S[S.scale == s], *tt).has_cue_row.mean() - ok_only(sel(S[S.scale == s], *tt)).has_cue_row.mean()) * 100
          for s in SIZES for tt in F12)
hl.append(f"6. 按“完整上下文答对”筛选以后比例变化大的是 arithmetic（不在 F1 里，{' / '.join(ar_s)}）：全部留出题里 "
          + " / ".join(pct(int(y.has_cue_row.sum()), len(y)) for y in ar.values()) + " 带线索行，答对的题里 "
          + " / ".join(pct(*((int(ok_only(y).has_cue_row.sum()), len(ok_only(y))))) for y in ar.values()) + "。"
          "带线索行的 arithmetic 题完整上下文答对 " + " / ".join("{}/{}".format(*fc(y[y.has_cue_row])) for y in ar.values())
          + "，没有线索行的 " + " / ".join("{}/{}".format(*fc(y[~y.has_cue_row])) for y in ar.values())
          + f"（完整版的线索行写着答案）。F1、F2 用到的题（v1 constant、progression、dist3，v2 progression、+k），筛选前后比例最多差 {gap:.1f} 个百分点（第 1 节）。")
A("\n".join(hl) + "\n")

# ---- table 1 ----
A("## 1. 留出题（`stats_eval.py`）：带线索行的题\n")
A("格子是“带线索行的题 / 题数（比例）”。左边四列是 `items.csv.gz` 里的全部留出题，右边四列只算完整上下文答对的题（`full_correct`，F1、F2 只用这些）。"
  "逐题提示相同（sha256）的规模：" + ident_txt + "。7B 没有 arithmetic 向量，生成时少了 arithmetic 这一段，后面的随机数流整体错开。\n")
A("| 题 | " + " | ".join(f"{s} 全部" for s in SIZES) + " | " + " | ".join(f"{s} 答对的" for s in SIZES) + " |")
A("|---|" + "---|" * 8)
for task, target in [("v1", t) for t in V1_ORDER] + [("v2", t) for t in V2_ORDER[:4]] + [("v2", "prog:*")] + \
        [("v2", t) for t in V2_ORDER[4:]] + [("v2", "plus:*")]:
    cells = []
    for only in (False, True):
        for s in SIZES:
            y = sel(S[S.scale == s], task, target)
            y = ok_only(y) if only else y
            cells.append(cell(int(y.has_cue_row.sum()), len(y)) if len(y) else "–")
    A(f"| {tname(task, target)} | " + " | ".join(cells) + " |")
A("")
A("v1 progression 按 d 拆开（v1 的示例矩阵 d 随机）：\n")
A("| d | " + " | ".join(f"{s} 全部" for s in SIZES) + " | " + " | ".join(f"{s} 答对的" for s in SIZES) + " |")
A("|---|" + "---|" * 8)
for dd in DS:
    cells = []
    for only in (False, True):
        for s in SIZES:
            y = sel(S[S.scale == s], "v1", "progression")
            y = y[y.d == dd]
            y = ok_only(y) if only else y
            cells.append(cell(int(y.has_cue_row.sum()), len(y)) if len(y) else "–")
    A(f"| {dd:+d} | " + " | ".join(cells) + " |")
A("")

# ---- table 2 ----
A("## 2. 线索行里写的是什么（留出题）\n")
A("只看带线索行的题，全部留出题（不按答对筛）。逐题提示相同的规模合成一行。“2 行以上”：同一题的两个示例各有一条线索行。"
  "位置数的是线索行条数：示例 1 / 示例 2 / 查询矩阵（示例 2 紧挨着查询矩阵）。“= 答案”：线索行第三格就是本题答案的题数。\n")
A("| 题 | 规模 | 带线索行 | 2 行以上 | 示例 1 / 示例 2 / 查询矩阵 | 打乱版 = 答案 | 完整版 = 答案 |")
A("|---|---|---|---|---|---|---|")
for task, target in ALL_T:
    if target.startswith("plus"):
        continue
    for grp in ident[(task, target)]:
        y = sel(S[S.scale == grp[0]], task, target)
        c = y[y.has_cue_row]
        w = c.cue_where.str.split(";").explode()
        A(f"| {tname(task, target)} | {' / '.join(grp)} | {cell(len(c), len(y))} | {int((c.n_cue_rows >= 2).sum())} | "
          f"{int(w.str.startswith('shot1').sum())} / {int(w.str.startswith('shot2').sum())} / {int(w.str.startswith('query').sum())} | "
          f"{int(c.cue_corrupted_is_answer.sum())} | {int(c.cue_intact_is_answer.sum())} |")
A("")
A(f"+k 任务不在表里：`has_cue_x`（有 x = q 的示例行）在四个规模的 {n_plus_all} 道题里有 {n_plus_x} 道是 True；这些行的 `has_cue_row` 填的就是 `has_cue_x`。\n")

# ---- table 3 ----
A("## 3. 规则移植（`transplant2.py`，表 A）\n")
A("Webb 题：查询行 [a+d] [a+2d]，dist3 的答案 a，progression 的答案 a+3d。表 A 用到三种提示：打乱（K=2）、完整 K=2、完整 K=0；"
  "打乱和完整 K=2 用同一对示例，线索行也是同一行。线索行 = 某个示例矩阵里以 (a+d, a+2d) 开头的行。"
  + ("14B 和 32B 是同一批 100 题（`items.json` 相同），下面两行数字相同。" if same_14_32 else "") + "\n")
A("| 规模 | K=2 提示带线索行 | K=0 提示 | 2 行以上 | 示例 1 / 示例 2 | 打乱版线索格 = a / = a+3d / 其他 | 完整 K=2 线索格 = a / = a+3d / 其他 | 带线索行的题号 |")
A("|---|---|---|---|---|---|---|---|")
for s in SIZES:
    y = T[T.scale == s]
    c = y[y.has_cue_row]
    w = c.cue_where.str.split(";").explode()
    ca, cp = c.cue_corrupted_is_answer.astype(bool), c.cue_corrupted_is_alt.astype(bool)
    ia, ip = c.cue_intact_is_answer.astype(bool), c.cue_intact_is_alt.astype(bool)
    A(f"| {s} | {cell(len(c), len(y))} | {int(y.has_cue_row_K0.astype(bool).sum())}/{len(y)} | {int((c.n_cue_rows >= 2).sum())} | "
      f"{int(w.str.startswith('shot1').sum())} / {int(w.str.startswith('shot2').sum())} | "
      f"{int(ca.sum())} / {int(cp.sum())} / {int((~ca & ~cp).sum())} | {int(ia.sum())} / {int(ip.sum())} / {int((~ia & ~ip).sum())} | "
      f"{', '.join(map(str, c.item.tolist())) or '–'} |")
A("")
ia_items = {s: T[(T.scale == s) & T.cue_intact_is_answer.astype(bool)].item.tolist() for s in SIZES}
ip_items = {s: T[(T.scale == s) & T.cue_intact_is_alt.astype(bool)].item.tolist() for s in SIZES}
A("完整 K=2 里线索格 = a 的题（" + "，".join(f"{s} 第 {', '.join(map(str, v))} 题" for s, v in ia_items.items() if v) + "）："
  "示例和题目是同一组数、同一个循环方向的拉丁方，dist3 的答案那一行直接写在示例里"
  + ("（`transplant_clean.md` 提到的 3B 第 62、93 题就是这两道）。" if ia_items["3B"] == [62, 93] else "。") +
  "线索格 = a+3d 的题（" + "，".join(f"{s} 第 {', '.join(map(str, v))} 题" for s, v in ip_items.items() if v) + "）："
  "示例里有一行 [a+d] [a+2d] [a+3d]，完整版里也摆着 progression 的答案。\n")

# ---- section 4: replay checks ----
A("## 4. 重放是怎么核对的\n")
A("脚本 `p7/cue_flags.py`，任何一项对不上就报错停下（`STOP: replay check failed ...`），这次全部通过："
  f"{len(CHECKS)} 项整体检查，逐题检查 {sum(ITEM_CHECKS.values())} 次。\n")
A("**留出题（`stats_eval.py`）**\n")
A("- 按 `stats_eval.py` 的 `rebuild_v1` / `rebuild_v2` 原样重建 `rule_fv.py`（种子 0，每条规则 train 200 / valid 120 / test 200，K=2）和 "
  "`prog_succ.py`（种子 1，每个 d 120 / 80 / 120）的数据。重建出的第一道测试题的三种提示（完整、打乱、零样本）和四个规模 "
  f"`v1_K2/config.json`（5 条规则）、`v2_prog_succ/config.json`（4 个 d）里存的逐字相同（共 {len(SIZES) * (len(ALL) + len(DS))} 组），两个 config 的数据参数也和 `stats_eval.py` 写死的值相同。"
  "这两份数据决定留出题要排除哪些查询矩阵、哪些题算 seen_as_shot。")
metas = {HSTAT[s]["meta"] for s in SIZES}
mtxt = "，".join(f"种子 {m_[0]}，n_rule {m_[1]}，n_prog {m_[2]}，跑了 {' 和 '.join(m_[3])}" for m_ in metas)
A(f"- 按每个规模的 `meta.json`（{mtxt}）和它自己的 v1 目标顺序（= `summary.json` 的 extracted，"
  "7B 没有 arithmetic）重放留出题：出题、排除 train / valid 查询矩阵、抽两个示例（不等于题目矩阵）、生成完整和打乱提示，打乱失败的题跳过，题号空出来。")
for s in SIZES:
    h = HSTAT[s]
    A(f"  - {s}：`items.csv.gz` {h['n_rows']} 行（题 × 条件），{h['n_items']} 道题；重放出的题号集合相同，矩阵、答案、seen_as_shot "
      f"{h['n_items']}/{h['n_items']} 一致。各目标题数：" + "，".join(f"{tname(*tt)} {n}" for tt, n in h["by_target"].items()) + "。")
A("- 每题还核对重放出的两种提示：完整提示 = 重放的两个示例 + 查询矩阵前两行 + 查询行；打乱提示每行前两格不变，第三格是完整版的一个重排，没有一行符合规则；"
  "两种提示里的线索行是同一些行。+k 题：完整提示 = 重放的 6 个示例 + 查询，打乱后的标签 = 重放的标签，没有一行 x + k = y。")
A("")
A("**规则移植（`transplant2.py`，种子 3）**\n")
t3 = TSTAT["3B"]
A("- 出题之前，脚本先按 d 抽 progression 提示算头均值，一直抽到模型每个 d 答对 100 题；答错几题没有存，所以光有种子定不下出题时的随机数状态。"
  "这里用到的抽样（randint、choice、sample、shuffle）每次只取梅森旋转的一个 32 位字，状态只由取了多少个字决定。")
A(f"- 重放均值循环：每个 d 答错 0–{MAX_WRONG} 题、比全答对多出不超过 {MAX_EXTRA_WORDS} 个字的所有组合，按字数去重后共 {t3['n_offsets']} 个可能的结束位置；"
  f"每个结束状态都和“种子状态往后数同样多个字”的状态相同（{t3['n_offsets']}/{t3['n_offsets']}，验证了一次抽样一个字）。"
  "按字数从小到大重放出题，取第一个 100 题全部和 `items.json` 相同的位置。另外不靠均值循环，从全答对的位置起逐字往后扫，找第一个能复现 100 题的位置。")
for s in SIZES:
    ts = TSTAT[s]
    pats = "、".join("(" + ", ".join(map(str, p)) + ")" for p in ts["patterns"])
    A(f"  - {s}：全答对时均值循环用 {ts['w_all']} 个字，对上的位置是 {ts['found']}（多 {ts['extra_words']} 个字）。"
      f"能走到这个位置的答错组合（d = −2, −1, +1, +2）有 {ts['n_patterns']} 种，答错最少 {ts['min_wrong']} 题：{pats}。"
      f"逐字扫描第一个复现 100 题的位置是 {ts['first_w']}"
      + ("，同一个位置。" if ts["first_w"] == ts["found"] else f"，早 {ts['found'] - ts['first_w']} 个字，两个位置出的题完全一样。"))
A("- 对上以后 100 题逐题比较：矩阵、d、a、a+3d 全部相同，300 个提示字符串（每题打乱、K=0、K=2）逐字相同；`transplant_items.csv` 每题的 d、a_dist3、a_prog 也一致。"
  "模型在哪个 d 上答错了几题定不下来（几种组合走到同一个位置），出题时的随机数状态是确定的，所以示例和打乱后的排列都和原来一样。")
A("")
A("没有重放不了的部分，CSV 里没有 unknown 的题。`replay` 列：`seed`（留出题，种子就能定）、`seed+mean_loop`（规则移植，另外枚举了均值循环的答错次数）。\n")

# ---- section 5: columns ----
A("## 5. `cue_flags.csv` 的列\n")
A("每题一行。留出题用 (`scale`, `task`, `target`, `item`) 和对应规模的 `items.csv.gz` 对上（`source` = stats_eval）；"
  "规则移植用 (`scale`, `item`) 和 `transplant_items.csv` 对上（`source` = transplant，`task` = transplant，`target` = dist3|prog）。\n")
A("| 列 | 含义 |")
A("|---|---|")
for c_, m_ in [
    ("matrix, answer", "查询矩阵（行用竖线 `\\|` 隔开，+k 题是 `q(q+k)`）和答案，重放得到，和 `items.csv.gz`、`items.json` 核对过；规则移植的 answer 是 dist3 的答案 a"),
    ("alt_answer", "规则移植：progression 的答案 a+3d"),
    ("d, k", "progression 的步长 d（v1 progression、v2 prog、规则移植）；+k 任务的 k"),
    ("seen_as_shot, full_correct", "seen_as_shot 重放得到（和 `items.csv.gz` 一致）；full_correct 从 `items.csv.gz` 抄来（模型完整上下文答对没有），规则移植没有这两列"),
    ("has_cue_row", "打乱版提示里有线索行（示例或查询矩阵里有一行前两格 = 查询行前两格）；+k 题填 has_cue_x"),
    ("has_cue_row_intact", "同样的判断用在完整版提示上（留出题的 clean_full，规则移植的 full_K2），和 has_cue_row 全部相同"),
    ("has_cue_row_K0", "规则移植的 K=0 提示（只有查询矩阵）"),
    ("n_cue_rows, cue_where", "线索行条数和位置（`shot1:row2` = 第 1 个示例的第 2 行；`query:rowN` = 查询矩阵；+k 是 `demoN`）"),
    ("cue_value_corrupted, cue_value_intact", "线索行第三格，打乱版 / 完整版；多条时按提示顺序用 `/` 连起来"),
    ("cue_corrupted_is_answer, cue_intact_is_answer", "有线索行，且第三格就是本题答案（规则移植：a）；没有线索行时为 False"),
    ("cue_corrupted_is_alt, cue_intact_is_alt", "规则移植：线索行第三格是 a+3d"),
    ("has_cue_x, cue_x_label_corrupted, cue_x_label_intact", "+k 题：有 x = q 的示例行，和它的标签（打乱 / 完整）"),
    ("context_intact, labels_corrupted", "完整版的全部上下文行（示例之间 `;`，行之间竖线 `\\|`，最后一段是查询矩阵的两行）和打乱版里同样顺序的最后一格；靠这两列不重放也能重算所有标记"),
    ("replay", "`seed` 或 `seed+mean_loop`，见第 4 节"),
]:
    A(f"| {c_} | {m_} |")
A("")
A(f"重跑：在 `02_rpm_rule_fv/` 下 `python -I -B p7/cue_flags.py`（不用模型，导入之后约 {time.time() - t0:.0f} 秒）。\n")
open(os.path.join(OUT, "cue_flags.md"), "w").write("\n".join(md))
log(f"wrote cue_flags.md; {len(CHECKS)} checks and {sum(ITEM_CHECKS.values())} per-item checks passed")
for k_, v_ in ITEM_CHECKS.items():
    log(f"  per-item check passed {v_}x: {k_}")
