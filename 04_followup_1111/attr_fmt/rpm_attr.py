"""Multi-attribute text Raven matrices for the cross-attribute experiments (phase 2, 2026-11-09).

Starting point: the team's phase-2 item plan.

A cell has three attributes, as in RAVEN / I-RAVEN (Zhang et al. 2019; Hu et al. 2021):
  size   digit 1..9                      rules: constant, progression (d = +-1, +-2), distribute_three
  color  digit 1..9                      same rules
  shape  a word from SHAPES (nominal)    rules: constant, distribute_three (no order, so no progression)
Rules act along rows, one rule per attribute; the numeric rules and their ambiguity checks are rpm_gen's
(phase 1, unchanged). Cell formats:
  named     "(size 5, color 7, shape circle)"     default
  pos       "(5, 7, circle)"
  named_cs  "(color 7, size 5, shape circle)"     size and color swapped (control: slot position vs attribute name)
  pos_cs    "(7, 5, circle)"
A task is one (rule, attribute) pair, progression with a fixed d (task names like "dist3@color", "prog+1@size").
The answer is the target attribute of the last cell, one token: the prompt stops right before it,
  size  "... (size "                     -> "5"
  color "... (size 5, color "            -> "7"
  shape "... (size 5, color 7, shape"    -> " circle"
(named format; for pos: "(", "(5, ", "(5, 7,"). Digits are separate tokens after "(" and after a space in Qwen2.5 and
Llama-3; shape words are checked to be single " word" tokens by tok_check.py.

Background (non-target attributes):
  simple  each non-target attribute has one value for the whole matrix
  multi   the three attributes follow three different rules (constant, distribute_three, progression; shape is
          never progression), so the target rule appears nowhere else in the prompt
Prompt = K solved example matrices of the same task + the query matrix (2 rows + the start of row 3), blank lines
between matrices. Variants: full; corrupted (third cells of the TARGET attribute shuffled across all context rows until
no context row obeys the target rule; other attributes untouched); zero (only the query row).

Splits: per task, every distinct target-attribute 3x3 matrix that passes the checks is enumerated, shuffled with the
task's seed and cut into train / valid / test (35 / 15 / 50 %). Query items of a split use only that split's matrices;
example matrices (shots) always come from train. So no test target matrix is ever seen in this task's extraction or layer
choice (size and colour tasks with the same rule split the same pool separately, so the other one may have seen it).
Test items use each test matrix at most once (n_test is capped by the pool); train / valid items may reuse matrices
(with other backgrounds and shots).
"""
import itertools
import random
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "02_rpm_rule_fv"))
import rpm_gen as G  # noqa: E402

ATTRS = ["size", "color", "shape"]
# order of the attributes inside a cell, per format; "_cs" swaps size and color (control: slot position vs attribute name)
ORDERS = {"named": ["size", "color", "shape"], "pos": ["size", "color", "shape"],
          "named_cs": ["color", "size", "shape"], "pos_cs": ["color", "size", "shape"],
          # 11/11 (04_followup_1111/attr_fmt, design review 1.3 B): shape first, "(shape circle, size 5, color 7)"
          "named_sf": ["shape", "size", "color"]}
NUMERIC = ["size", "color"]
# chosen by tok_check.py: single tokens (" circle" etc.) in Qwen2.5 and Llama-3 tokenizers
SHAPES = ["circle", "square", "triangle", "star", "heart", "diamond", "cross"]
DS = [-2, -1, 1, 2]
SPLIT_FRAC = (0.35, 0.15, 0.5)


def task_name(rule, attr, d=None):
    short = {"constant": "const", "distribute_three": "dist3", "progression": "prog"}[rule]
    return f"{short}{d:+d}@{attr}" if rule == "progression" else f"{short}@{attr}"


def parse_task(name):
    r, attr = name.split("@")
    if r.startswith("prog"):
        return "progression", attr, int(r[4:])
    return {"const": "constant", "dist3": "distribute_three"}[r], attr, None


def default_tasks(with_d2=False):
    t = [task_name(r, a) for r in ("constant", "distribute_three") for a in ATTRS]
    t += [task_name("progression", a, d) for d in ((1, -1, 2, -2) if with_d2 else (1, -1)) for a in NUMERIC]
    return t


# ---------------- target-attribute matrices ----------------
def nominal_rules(rows):
    """Nominal rules (constant, distribute_three) obeyed by all given rows of one shape matrix."""
    out = []
    if all(r[0] == r[1] == r[2] for r in rows):
        out.append("constant")
    s = set(rows[0])
    if len(s) == 3 and all(set(r) == s for r in rows) and len({tuple(r) for r in rows}) == len(rows) \
            and all(len({r[i] for r in rows}) == len(rows) for i in range(3)):
        out.append("distribute_three")
    return out


def nominal_ok(rule, m):
    """Shape matrix checks, mirroring rpm_gen.make_item: context obeys only `rule`, row 3 completes it, the query row
    does not repeat a context row, the answer is unique under the rule."""
    ctx, q = m[:2], m[2][:2]
    if nominal_rules(ctx) != [rule] or nominal_rules(m) != [rule]:
        return False
    if any(r[:2] == q for r in ctx):
        return False
    if rule == "constant":
        return q[0] == q[1] == m[2][2] and len({r[0] for r in m}) == 3
    s = set(m[0])
    rest = s - set(q)
    return len(rest) == 1 and m[2][2] in rest and not any(r[2] == m[2][2] for r in ctx)


def numeric_ok(rule, m, d=None):
    if d is not None and m[0][1] - m[0][0] != d:
        return False
    return G.matrix_rules(m) == [rule] and G.make_item(rule, [list(r) for r in m]) is not None \
        and len({tuple(r) for r in m}) == 3


def latin_squares(vals):
    """All 3x3 Latin squares whose rows are cyclic shifts of an ordering of the 3 values (RAVEN distribute_three)."""
    out = set()
    for base in itertools.permutations(vals):
        rows = [list(base), list(base[1:] + base[:1]), list(base[2:] + base[:2])]
        for order in itertools.permutations(range(3)):
            out.add(tuple(tuple(rows[i]) for i in order))
    return out


def enumerate_matrices(rule, attr, d=None):
    """Every distinct target matrix (tuple of tuples) of a task that passes the checks, sorted."""
    nominal = attr == "shape"
    vals = range(len(SHAPES)) if nominal else range(G.LO, G.HI + 1)
    cands = set()
    if rule == "constant":
        for a, b, c in itertools.permutations(vals, 3):
            cands.add(((a,) * 3, (b,) * 3, (c,) * 3))
    elif rule == "distribute_three":
        for trio in itertools.combinations(vals, 3):
            cands |= latin_squares(trio)
    elif rule == "progression":
        assert not nominal and d in DS
        starts = [s for s in vals if G.ok(s + 2 * d)]
        for ss in itertools.permutations(starts, 3):
            cands.add(tuple((s, s + d, s + 2 * d) for s in ss))
    else:
        raise ValueError(rule)
    ok = (lambda m: nominal_ok(rule, [list(r) for r in m])) if nominal else (lambda m: numeric_ok(rule, m, d))
    return sorted(m for m in cands if ok(m))


def split_matrices(task, seed=0):
    """Disjoint train / valid / test lists of target matrices for a task (deterministic in task and seed)."""
    rule, attr, d = parse_task(task)
    ms = enumerate_matrices(rule, attr, d)
    rng = random.Random(f"{seed}:{task}")
    rng.shuffle(ms)
    n = len(ms)
    a, b = int(round(SPLIT_FRAC[0] * n)), int(round((SPLIT_FRAC[0] + SPLIT_FRAC[1]) * n))
    return {"train": ms[:a], "valid": ms[a:b], "test": ms[b:]}


# ---------------- whole matrices (all three attributes) ----------------
def background_matrix(attr, rule, rng, d=None):
    """A non-target attribute's matrix following `rule` ("fixed" = one value everywhere)."""
    nominal = attr == "shape"
    if rule == "fixed":
        v = rng.randrange(len(SHAPES)) if nominal else rng.randint(G.LO, G.HI)
        return [[v] * 3 for _ in range(3)]
    if nominal:
        while True:
            if rule == "constant":
                a, b, c = rng.sample(range(len(SHAPES)), 3)
                m = [[a] * 3, [b] * 3, [c] * 3]
            else:
                base = rng.sample(range(len(SHAPES)), 3)
                m = [base, base[1:] + base[:1], base[2:] + base[:2]]
                rng.shuffle(m)
            if nominal_rules(m) == [rule] and nominal_rules(m[:2]) == [rule]:
                return [list(r) for r in m]
    while True:
        m = G.gen_matrix(rule, rng)
        if d is None or (rule == "progression" and m[0][1] - m[0][0] == d):
            return [list(r) for r in m]


MULTI_ASSIGN = [  # (size, color, shape): each attribute a different rule, shape never progression
    ("progression", "constant", "distribute_three"), ("progression", "distribute_three", "constant"),
    ("constant", "progression", "distribute_three"), ("distribute_three", "progression", "constant"),
]


def make_matrix(task, tmat, rng, mode, order=None):
    """Complete matrix {attr: 3x3} with the target attribute = tmat; mode simple / multi. None if a check fails.
    order: attribute order in the cell text (decides which values of the answer cell the prompt shows)."""
    order = order or ATTRS
    rule, attr, d = parse_task(task)
    if mode == "simple":
        rules = {a: (rule if a == attr else "fixed") for a in ATTRS}
    else:
        cands = [dict(zip(ATTRS, asg)) for asg in MULTI_ASSIGN if dict(zip(ATTRS, asg))[attr] == rule]
        rules = rng.choice(cands)
    m = {}
    for a in ATTRS:
        if a == attr:
            m[a] = [list(r) for r in tmat]
        else:
            bd = rng.choice([-2, -1, 1, 2]) if rules[a] == "progression" else None
            m[a] = background_matrix(a, rules[a], rng, bd)
    # the answer must not be readable from the part of the answer cell that is shown (attributes before it)
    pos = order.index(attr)
    if attr != "shape":
        shown = [m[a][2][2] for a in order[:pos] if a != "shape"]
        if m[attr][2][2] in shown:
            return None
    # numeric target matrix must differ from the other numeric attribute's matrix (no parallel copying)
    for a in NUMERIC:
        if a != attr and attr != "shape" and m[a] == m[attr]:
            return None
    return {"task": task, "rule": rule, "attr": attr, "d": d, "mode": mode, "rules": rules, "m": m,
            "answer": m[attr][2][2]}


# ---------------- text ----------------
def cell_text(vals, fmt, upto=None):
    """vals = (size, color, shape index). upto = attribute to stop before (query cell), None = whole cell."""
    words = {"size": str(vals[0]), "color": str(vals[1]), "shape": SHAPES[vals[2]]}
    order = ORDERS[fmt]
    if fmt.startswith("named"):
        parts = [f"{a} {words[a]}" for a in order]
        if upto is None:
            return "(" + ", ".join(parts) + ")"
        i = order.index(upto)
        head = ", ".join(parts[:i])
        head = "(" + head + (", " if i else "")
        return head + (f"{upto} " if upto != "shape" else "shape")
    parts = [words[a] for a in order]
    if upto is None:
        return "(" + ", ".join(parts) + ")"
    i = order.index(upto)
    head = "(" + ", ".join(parts[:i])
    if i == 0:
        return head
    return head + (", " if upto != "shape" else ",")


def answer_text(item):
    return SHAPES[item["answer"]] if item["attr"] == "shape" else str(item["answer"])


def answer_token_text(item):
    """The token string the model should produce next."""
    return " " + SHAPES[item["answer"]] if item["attr"] == "shape" else str(item["answer"])


def cells(m, i, j):
    return (m["size"][i][j], m["color"][i][j], m["shape"][i][j])


def matrix_text(m, fmt, query_attr=None, rows=3):
    """Full matrix text, or (query_attr given) two rows + the query row up to the target attribute."""
    lines = []
    for i in range(rows if query_attr is None else 2):
        lines.append(" ".join(cell_text(cells(m, i, j), fmt) for j in range(3)))
    if query_attr is not None:
        q = [cell_text(cells(m, 2, j), fmt) for j in range(2)] + [cell_text(cells(m, 2, 2), fmt, upto=query_attr)]
        lines.append(" ".join(q))
    return "\n".join(lines)


def corrupt_target(mats, attr, rule, rng):
    """Shuffle the target attribute's third cells across all context rows (rows 0-1 of the query matrix, all rows of
    the shots) until no context row obeys `rule` in that attribute. mats: list of matrix dicts, last = query.
    Returns new list of matrix dicts (deep copies) or None."""
    flat = [(k, i) for k, mm in enumerate(mats) for i in range(3 if k < len(mats) - 1 else 2)]
    nominal = attr == "shape"
    sets = [set(mm[attr][0]) for mm in mats]

    def obeys(row, s):
        if nominal:
            return (rule == "constant" and row[0] == row[1] == row[2]) or \
                   (rule == "distribute_three" and len(set(row)) == 3 and set(row) == s)
        return G.row_obeys(rule, row, s)

    for _ in range(2000):
        labs = [mats[k][attr][i][2] for k, i in flat]
        rng.shuffle(labs)
        new = [{a: [list(r) for r in mm[a]] for a in ATTRS} for mm in mats]
        for (k, i), lab in zip(flat, labs):
            new[k][attr][i][2] = lab
        if not any(obeys(new[k][attr][i], sets[k]) for k, i in flat):
            return new
    return None


def build_prompt(item, shots, variant, fmt, rng):
    """shots: list of matrix dicts (solved, same task). variant: full / corrupted / zero."""
    attr = item["attr"]
    if variant == "zero":
        q = [cell_text(cells(item["m"], 2, j), fmt) for j in range(2)] + [cell_text(cells(item["m"], 2, 2), fmt, upto=attr)]
        return " ".join(q)
    mats = [s for s in shots] + [item["m"]]
    if variant == "corrupted":
        mats = corrupt_target(mats, attr, item["rule"], rng)
        if mats is None:
            return None
    blocks = [matrix_text(mm, fmt) for mm in mats[:-1]] + [matrix_text(mats[-1], fmt, query_attr=attr)]
    return "\n\n".join(blocks)


# ---------------- items per split ----------------
def make_items(task, split_mats, split, n, rng, mode, K, fmt, train_mats=None, reuse=True, avoid_cue=False):
    """Up to n query items of a task for one split. Query target matrices come from split_mats, each used once in a
    shuffled pass; with reuse=True further passes reuse them (other backgrounds and shots), with reuse=False the items
    stop when the pool is used up. Shots from train_mats (target matrix != query's)."""
    train_mats = train_mats if train_mats is not None else split_mats
    pool = list(split_mats)
    rng.shuffle(pool)
    out, i = [], 0
    while len(out) < n:
        if i >= len(pool):
            if not reuse:
                break
            i = 0
            rng.shuffle(pool)
        tmat = pool[i]
        i += 1
        it = None
        for _ in range(20):                                   # another background if a check fails
            it = make_matrix(task, tmat, rng, mode, ORDERS[fmt])
            if it is not None:
                break
        if it is None:
            continue
        shots = []
        for _ in range(500):
            if len(shots) >= K:
                break
            sm = rng.choice(train_mats)
            if sm == tmat:
                continue
            if avoid_cue and any(tuple(r[:2]) == tuple(tmat[2][:2]) for r in sm):   # no cue row in the shots (11/10)
                continue
            s = make_matrix(task, sm, rng, mode, ORDERS[fmt])
            if s is not None:
                shots.append(s["m"])
        if len(shots) < K:
            continue
        it = dict(it, split=split, tmat="|".join("".join(str(v) for v in r) for r in tmat),
                  shots=["|".join("".join(str(v) for v in r) for r in s[it["attr"]]) for s in shots])
        it["full"] = build_prompt(it, shots, "full", fmt, rng)
        it["corrupted"] = build_prompt(it, shots, "corrupted", fmt, rng)
        it["zero"] = build_prompt(it, shots, "zero", fmt, rng)
        it["answer_tok"] = answer_token_text(it)
        out.append(it)
    return out


def build_task_data(task, n=(("train", 200), ("valid", 120), ("test", 200)), mode="simple", K=2, fmt="named", seed=0,
                    n_multi_test=0, no_cue_test=False):
    """All splits of one task. Deterministic in (task, mode, K, fmt, seed[, no_cue_test]). no_cue_test (11/10): test items
    (simple and multi) get shots without cue rows; train / valid are unchanged."""
    sm = split_matrices(task, seed)
    rng = random.Random(f"items:{seed}:{task}:{mode}:{K}:{fmt}" + (":nocue" if no_cue_test else ""))
    data = {}
    for split, k in n:
        data[split] = make_items(task, sm[split], split, k, rng, mode, K, fmt, train_mats=sm["train"],
                                 reuse=(split != "test"), avoid_cue=no_cue_test and split == "test")
    if n_multi_test:
        data["test_multi"] = make_items(task, sm["test"], "test", n_multi_test, rng, "multi", K, fmt,
                                        train_mats=sm["train"], reuse=False, avoid_cue=no_cue_test)
    return data, sm


# ---------------- per-item features of the target attribute (11/10 review: cue rows, lookup) ----------------
def _decode(enc):
    return [[int(c) for c in r] for r in enc.split("|")]


def item_features(it):
    """Target-attribute features of one item, as candidate columns (digit v -> v, shape s -> 10 + s):
    cue rows = rows of the shots whose first two values equal the query row's (the query matrix's own context rows never
    do); lookup = second value of the query matrix's context row that starts with the query row's last value (on a
    Latin square this is the dist3 answer); col0_other = first values of the query matrix's context rows not in the
    query row; ctx_first = first values of the two context rows. Values come from the full matrices: corruption only
    moves third cells, so first and second values are the same in the corrupted prompt."""
    attr = it["attr"]
    off = 10 if attr == "shape" else 0
    m = it["m"][attr]
    c0, c1, (q0, q1) = m[0], m[1], m[2][:2]
    shots = [_decode(e) for e in it["shots"]]
    cue = [r for s in shots for r in s if r[:2] == [q0, q1]]
    look = [r for r in (c0, c1) if r[0] == q1]
    return {"n_cue": len(cue), "has_lookup": bool(look), "lookup": (look[0][1] + off) if look else -99,
            "ctx_first": [c0[0] + off, c1[0] + off], "col0_other": sorted(v + off for v in {c0[0], c1[0]} - {q0, q1}),
            "q0": q0 + off, "q1": q1 + off}


if __name__ == "__main__":
    for t in default_tasks(with_d2=True):
        sm = split_matrices(t)
        print(t, {k: len(v) for k, v in sm.items()})
    d, _ = build_task_data("dist3@color", n=(("test", 1),))
    print(d["test"][0]["full"])
    print("answer:", repr(d["test"][0]["answer_tok"]))
    print("--- corrupted\n" + d["test"][0]["corrupted"])
    d, _ = build_task_data("const@shape", n=(("test", 1),), mode="multi", fmt="pos")
    print(d["test"][0]["full"], "->", repr(d["test"][0]["answer_tok"]), d["test"][0]["rules"])
