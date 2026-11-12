"""Unit tests for rpm_gen: every generated item is checked with the rule solver.

Run: python -m pytest -q test_rpm_gen.py   (or: python test_rpm_gen.py)
"""
import random
import re

import rpm_gen as G

N = 300


def parse(prompt):
    """Back from text to (context matrices, query row)."""
    blocks = prompt.split("\n\n")
    mats = []
    for b in blocks:
        rows = [list(map(int, re.findall(r"\[(\d)\]", line))) for line in b.split("\n")]
        mats.append(rows)
    q = mats[-1][-1]
    mats[-1] = mats[-1][:-1]
    return mats, q


def test_matrices_obey_exactly_one_rule():
    rng = random.Random(0)
    for rule in G.RULES:
        for _ in range(N):
            m = G.gen_matrix(rule, rng)
            assert all(G.LO <= v <= G.HI for r in m for v in r)
            assert G.matrix_rules(m) == [rule]
            assert G.matrix_rules(m[:2]) == [rule], "context rows alone must identify the rule"


def test_items_have_unique_answer():
    rng = random.Random(1)
    for rule in G.RULES:
        for _ in range(N):
            it = G.gen_item(rule, rng)
            m = it["matrix"]
            assert it["answer"] == m[2][2] == G.predict(rule, m[2][:2], m[:2])
            # brute force: exactly one digit completes the matrix under the context's rule
            fits = [v for v in range(G.LO, G.HI + 1)
                    if G.row_obeys(rule, m[2][:2] + [v], set(m[0])) and G.matrix_rules(m[:2] + [m[2][:2] + [v]]) == [rule]]
            assert fits == [it["answer"]], (rule, m, fits)
            assert all(r[:2] != m[2][:2] for r in m[:2])


def test_ambiguous_items():
    rng = random.Random(2)
    for rule, alt in G.PAIRS:
        for _ in range(N):
            it = G.gen_ambiguous(rule, alt, rng)
            m = it["matrix"]
            assert G.matrix_rules(m[:2]) == [rule]
            assert G.matrix_rules(m) == [rule]
            pa = it["preds"][alt]
            assert pa is not None and pa != it["answer"] and G.LO <= pa <= G.HI
            # the query row alone really is consistent with both rules
            assert G.row_obeys(alt, m[2][:2] + [pa], set(m[0])) or alt == "distribute_three"
            assert G.row_obeys(rule, m[2], set(m[0]))
            assert all(r[:2] != m[2][:2] for r in m[:2])


def test_infeasible_pairs_really_infeasible():
    # a constant query [a,a] can never be a progression row or a set row
    for a in range(G.LO, G.HI + 1):
        assert G.predict("progression", [a, a], []) is None
        assert G.predict("distribute_three", [a, a], [[1, 2, 3], [2, 3, 1]]) is None


def test_prompts_roundtrip_and_corruption():
    rng = random.Random(3)
    n_none = 0
    for rule in G.RULES:
        shots_pool = [G.gen_matrix(rule, rng) for _ in range(50)]
        for k in (0, 2):
            for _ in range(100):
                it = G.gen_item(rule, rng)
                shots = rng.sample(shots_pool, k)
                full = G.build_prompt(it, shots, "full", rng)
                mats, q = parse(full)
                assert q == it["matrix"][2][:2]
                assert mats[-1] == it["matrix"][:2] and mats[:-1] == shots
                assert full.endswith(" [")
                zero = G.build_prompt(it, shots, "zero", rng)
                assert zero == "[%d] [%d] [" % tuple(q)
                cor = G.build_prompt(it, shots, "corrupted", rng)
                if cor is None:
                    n_none += 1
                    continue
                cm, cq = parse(cor)
                assert cq == q
                # first two cells untouched, multiset of labels preserved, no context row obeys the rule
                assert [r[:2] for b in cm for r in b] == [r[:2] for b in mats for r in b]
                assert sorted(r[2] for b in cm for r in b) == sorted(r[2] for b in mats for r in b)
                sets = [set(b[0]) for b in mats]
                assert not any(G.row_obeys(rule, r, sets[i]) for i, b in enumerate(cm) for r in b)
    assert n_none < 0.2 * 4 * 2 * 100


def test_reproducible():
    a = G.make_dataset(20, 10, seed=7)
    b = G.make_dataset(20, 10, seed=7)
    c = G.make_dataset(20, 10, seed=8)
    assert a == b and a != c


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
