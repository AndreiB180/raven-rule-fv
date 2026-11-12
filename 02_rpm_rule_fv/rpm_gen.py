"""Text digit matrices (Webb-style) with RAVEN row rules, for rule-vector experiments.

A matrix is 3x3 single digits 1..9, rules act along rows (as in RAVEN):
  constant          [a, a, a]                     a differs between rows
  progression       [s, s+d, s+2d]                d in {-2,-1,1,2}, same d in every row, s differs
  distribute_three  rows are the three cyclic shifts of one ordering of a set {x,y,z} (a 3x3 Latin square)
  arithmetic        [a, b, a+b]                   addition only in this version

A prompt is K solved example matrices of the same rule (K = n_shots, may be 0) followed by the
query matrix: two context rows and the first two cells of row 3. The answer is the third cell,
one digit token:
    [3] [3] [3]
    [7] [7] [7]
    [5] [5] [

Prompt variants
  full       all context as generated
  corrupted  every context row keeps its first two cells, but the third cells ("labels") are
             shuffled across all context rows until no context row obeys the rule (Todd-style
             shuffled labels); query row unchanged
  zero       only the query row ("leakage index": how much the query row alone gives away)

Ambiguous items: the query row is also consistent with a second rule that predicts a different
answer. Feasible ordered pairs (context rule, alternative rule):
  (constant, arithmetic)  query [a, a]         -> a     vs 2a
  (arithmetic, constant)  query [a, a]         -> 2a    vs a
  (progression, arithmetic) query [a, a+d]     -> a+2d  vs 2a+d
  (arithmetic, progression) query [a, a+d]     -> 2a+d  vs a+2d
  (distribute_three, progression) set {a,a+d,a+2d}, query [a+d, a+2d] -> a vs a+3d  (Webb Fig. 2d)
  (distribute_three, arithmetic)  set {x,y,z}, query [x, y]           -> z vs x+y
Other pairs are impossible: a constant query [a,a] is never a progression or a set row, and a
non-distribute context defines no value set.
"""
import random

RULES = ["constant", "progression", "distribute_three", "arithmetic"]
LO, HI = 1, 9
PAIRS = [("constant", "arithmetic"), ("arithmetic", "constant"),
         ("progression", "arithmetic"), ("arithmetic", "progression"),
         ("distribute_three", "progression"), ("distribute_three", "arithmetic")]


def ok(v):
    return LO <= v <= HI


# ---------------- solver ----------------
def row_obeys(rule, row, ctx_set=None):
    """Does a complete row obey the rule? distribute_three needs the matrix's value set."""
    a, b, c = row
    if rule == "constant":
        return a == b == c
    if rule == "progression":
        return b - a == c - b and abs(b - a) in (1, 2)
    if rule == "arithmetic":
        return a + b == c
    if rule == "distribute_three":
        return ctx_set is not None and len(set(row)) == 3 and set(row) == ctx_set
    if rule == "copy":
        return a != b and b == c
    raise ValueError(rule)


def matrix_rules(rows):
    """Rules that all given complete rows of one matrix obey (rows share d / value set)."""
    out = []
    for r in RULES:
        if r == "distribute_three":
            s = set(rows[0])
            if len(s) == 3 and all(set(x) == s for x in rows) and len({tuple(x) for x in rows}) == len(rows) \
                    and all(len({x[i] for x in rows}) == len(rows) for i in range(3)):
                out.append(r)
        elif r == "progression":
            if all(row_obeys(r, x) for x in rows) and len({x[1] - x[0] for x in rows}) == 1:
                out.append(r)
        elif all(row_obeys(r, x) for x in rows):
            out.append(r)
    return out


def predict(rule, query, ctx_rows):
    """Rule's completion of the query row given the query matrix's context rows; None if undefined."""
    q0, q1 = query
    if rule == "constant":
        v = q0 if q0 == q1 else None
    elif rule == "progression":
        d = q1 - q0
        v = q1 + d if abs(d) in (1, 2) else None
    elif rule == "arithmetic":
        v = q0 + q1
    elif rule == "distribute_three":
        s = set(ctx_rows[0])
        if len(s) == 3 and all(set(r) == s for r in ctx_rows) and q0 != q1 and {q0, q1} <= s:
            v = (s - {q0, q1}).pop()
            # Latin-square columns: the answer must not repeat the column above it
            if any(r[2] == v for r in ctx_rows):
                v = None
        else:
            v = None
    else:
        raise ValueError(rule)
    return v if v is not None and ok(v) else None


# ---------------- generators ----------------
def gen_matrix(rule, rng):
    """One complete 3x3 matrix obeying `rule` (and, as context, no other rule)."""
    while True:
        if rule == "constant":
            vals = rng.sample(range(LO, HI + 1), 3)
            m = [[v, v, v] for v in vals]
        elif rule == "progression":
            d = rng.choice([-2, -1, 1, 2])
            starts = [s for s in range(LO, HI + 1) if ok(s + 2 * d)]
            ss = rng.sample(starts, 3)
            m = [[s, s + d, s + 2 * d] for s in ss]
        elif rule == "arithmetic":
            m = []
            for _ in range(3):
                a = rng.randint(LO, HI - 1)
                b = rng.randint(LO, HI - a)
                m.append([a, b, a + b])
        elif rule == "distribute_three":
            base = rng.sample(range(LO, HI + 1), 3)
            shifts = [base, base[1:] + base[:1], base[2:] + base[:2]]
            rng.shuffle(shifts)
            m = shifts
        if matrix_rules(m) == [rule] and matrix_rules(m[:2]) == [rule] and len({tuple(r) for r in m}) == 3:
            return m


def gen_ambiguous(rule, alt, rng):
    """Query matrix whose context obeys `rule` only, and whose query row is also consistent with `alt`."""
    assert (rule, alt) in PAIRS
    for _ in range(10000):
        if rule == "distribute_three":
            if alt == "progression":
                d = rng.choice([-2, -1, 1, 2])
                a = rng.randint(LO, HI)
                if not all(ok(a + k * d) for k in range(4)):
                    continue
                base = [a, a + d, a + 2 * d]
                q_row = base[1:] + base[:1]                   # [a+d, a+2d, a]
            else:
                x, y, z = rng.sample(range(LO, HI + 1), 3)
                if not ok(x + y) or x + y == z:
                    continue
                q_row = [x, y, z]
            others = [q_row[1:] + q_row[:1], q_row[2:] + q_row[:2]]
            rng.shuffle(others)
            m = others + [q_row]
        else:
            m = gen_matrix(rule, rng)
            if rule == "constant":                          # alt arithmetic: query [a, a]
                a = rng.randint(LO, 4)
                if a in (m[0][0], m[1][0]):
                    continue
                m[2] = [a, a, a]
            elif rule == "progression":                     # alt arithmetic: query [a, a+d]
                d = m[0][1] - m[0][0]
                cands = [s for s in range(LO, HI + 1) if ok(s + 2 * d) and ok(2 * s + d) and s != d
                         and s not in (m[0][0], m[1][0])]
                if not cands:
                    continue
                s = rng.choice(cands)
                m[2] = [s, s + d, s + 2 * d]
            elif rule == "arithmetic":
                if alt == "constant":
                    a = rng.randint(LO, 4)
                    m[2] = [a, a, 2 * a]
                else:
                    d = rng.choice([-2, -1, 1, 2])
                    a = rng.randint(LO, HI)
                    if not (ok(a + d) and ok(2 * a + d) and ok(a + 2 * d)) or a == d:
                        continue
                    m[2] = [a, a + d, 2 * a + d]
        item = make_item(rule, m, alt=alt)
        if item is not None:
            return item
    raise RuntimeError(f"could not generate ({rule}, {alt})")


def make_item(rule, m, alt=None):
    ctx, q, ans = m[:2], m[2][:2], m[2][2]
    if matrix_rules(ctx) != [rule] or not row_obeys(rule, m[2], set(m[0])) or predict(rule, q, ctx) != ans:
        return None
    if any(r[:2] == q for r in ctx):      # query row must not repeat a context row (answer would be a copy)
        return None
    preds = {r: predict(r, q, ctx) for r in RULES}
    if alt is not None and (preds[alt] is None or preds[alt] == ans):
        return None
    return {"rule": rule, "alt": alt, "matrix": m, "answer": ans, "preds": preds}


def gen_item(rule, rng):
    while True:
        it = make_item(rule, gen_matrix(rule, rng))
        if it is not None:
            return it


# ---------------- prompts ----------------
def fmt_row(r):
    return " ".join(f"[{v}]" for v in r)


def fmt_matrix(rows, query=None):
    s = "\n".join(fmt_row(r) for r in rows)
    if query is not None:
        s += ("\n" if rows else "") + fmt_row(query) + " ["
    return s


def corrupt_rows(rows_by_matrix, rule, rng):
    """Shuffle third cells across all context rows until no context row obeys `rule`."""
    flat = [(i, j) for i, rows in enumerate(rows_by_matrix) for j in range(len(rows))]
    for _ in range(1000):
        labels = [rows_by_matrix[i][j][2] for i, j in flat]
        rng.shuffle(labels)
        new = [[list(r) for r in rows] for rows in rows_by_matrix]
        for (i, j), lab in zip(flat, labels):
            new[i][j][2] = lab
        sets = [set(rows[0]) for rows in rows_by_matrix]
        if not any(row_obeys(rule, new[i][j], sets[i]) for i, j in flat):
            return new
    return None


def build_prompt(item, shots, variant, rng):
    """shots: list of solved example matrices (same rule). variant: full / corrupted / zero."""
    m = item["matrix"]
    if variant == "zero":
        return fmt_matrix([], m[2][:2])
    blocks = [list(map(list, s)) for s in shots] + [list(map(list, m[:2]))]
    if variant == "corrupted":
        blocks = corrupt_rows(blocks, item["rule"], rng)
        if blocks is None:
            return None
    parts = [fmt_matrix(b) for b in blocks[:-1]] + [fmt_matrix(blocks[-1], m[2][:2])]
    return "\n\n".join(parts)


def make_dataset(n_per_rule, n_amb_per_pair, seed):
    rng = random.Random(seed)
    items = [gen_item(r, rng) for r in RULES for _ in range(n_per_rule)]
    amb = [gen_ambiguous(r, a, rng) for r, a in PAIRS for _ in range(n_amb_per_pair)]
    return items, amb


# ---------------- copy control task ----------------
# Not a RAVEN rule: rows [a, b, b] ("repeat the second cell"). Its FV is the control for
# "the constant vector is just a copy vector".
def gen_copy_item(rng):
    while True:
        m = [rng.sample(range(LO, HI + 1), 2) for _ in range(3)]
        m = [[a, b, b] for a, b in m]
        if len({tuple(r[:2]) for r in m}) == 3 and not any(r[0] + r[1] == r[2] for r in m) \
                and not any(r[1] - r[0] == r[2] - r[1] for r in m):
            return {"rule": "copy", "alt": None, "matrix": m, "answer": m[2][2], "preds": {}}
