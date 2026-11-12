"""E4 items (dist3 | progression ambiguous matrices on size / color), shared by attr_transplant.py and the statistics.

legacy_items  the first design (11/09): random draws of rpm_gen.gen_ambiguous, d = +-1 only, matrices in the train /
              valid split of dist3@<attr> skipped; replaying it with the same rng (seed 7, size first) gives the same
              items as the original runs, so the statistics can attach the target matrix to each saved item
v2_items      the 11/10 design: every d = +-1 ambiguous matrix of the Webb form (set {a, a+d, a+2d}, query row
              [a+d, a+2d]; 12 per d, 24 per attribute), each used `per_matrix` times with other backgrounds and shots;
              shots come from the train split of dist3@<attr> and never share the query matrix's row set (same set,
              same cyclic direction, which includes the query matrix itself)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rpm_attr as A  # noqa: E402
from rpm_attr import G  # noqa: E402


def enc(m):
    return "|".join("".join(str(v) for v in r) for r in m)


def _shown_ok(mm, attr, fmt, answers):
    order = A.ORDERS[fmt]
    shown = [mm["m"][a][2][2] for a in order[:order.index(attr)] if a != "shape"]
    return not any(x in shown for x in answers)


def legacy_items(rng, attr, n, fmt="named", K=2, vec_tasks=None):
    t_d3 = A.task_name("distribute_three", attr)
    sm = A.split_matrices(t_d3)
    seen = {m for k in ("train", "valid") for m in sm[k]}
    items, tries = [], 0
    while len(items) < n and tries < 100000:
        tries += 1
        it = G.gen_ambiguous("distribute_three", "progression", rng)
        m = it["matrix"]
        d = m[2][1] - m[2][0]
        if d not in (1, -1) or tuple(map(tuple, m)) in seen:
            continue
        if vec_tasks is not None and A.task_name("progression", attr, d) not in vec_tasks:
            continue
        mm = A.make_matrix(t_d3, tuple(map(tuple, m)), rng, "simple")
        if mm is None:
            continue
        if not _shown_ok(mm, attr, fmt, (it["answer"], it["preds"]["progression"])):
            continue
        shots = []
        while len(shots) < K:
            s = A.make_matrix(t_d3, rng.choice(sm["train"]), rng, "simple")
            if s is not None:
                shots.append(s["m"])
        mm["full"] = A.build_prompt(mm, shots, "full", fmt, rng)
        mm.update(d=d, a_d3=it["answer"], a_pr=it["preds"]["progression"], tmat=enc(m), qset=enc([m[2]]),
                  shots_enc=[enc(s[attr]) for s in shots])
        items.append(mm)
    return items


def ambiguous_matrices():
    """All Webb-form dist3 | progression matrices with d = +-1 (24): query row [a+d, a+2d] of the set {a, a+d, a+2d}."""
    out = []
    for d in (1, -1):
        for a in range(G.LO, G.HI + 1):
            if not all(G.ok(a + k * d) for k in range(4)):
                continue
            base = [a, a + d, a + 2 * d]
            q = base[1:] + base[:1]
            others = [q[1:] + q[:1], q[2:] + q[:2]]
            for order in (others, others[::-1]):
                m = [list(r) for r in order] + [q]
                it = G.make_item("distribute_three", m, alt="progression")
                if it is not None:
                    out.append((d, m, it["answer"], it["preds"]["progression"]))
    return out


def v2_items(rng, attr, per_matrix=4, fmt="named", K=2):
    t_d3 = A.task_name("distribute_three", attr)
    train = A.split_matrices(t_d3)["train"]
    items = []
    for d, m, a_d3, a_pr in ambiguous_matrices():
        rowset = {tuple(r) for r in m}
        pool = [s for s in train if {tuple(r) for r in s} != rowset]
        for _ in range(per_matrix):
            mm = None
            for _ in range(50):
                mm = A.make_matrix(t_d3, tuple(map(tuple, m)), rng, "simple")
                if mm is not None and _shown_ok(mm, attr, fmt, (a_d3, a_pr)):
                    break
                mm = None
            if mm is None:
                continue
            shots = []
            while len(shots) < K:
                s = A.make_matrix(t_d3, rng.choice(pool), rng, "simple")
                if s is not None:
                    shots.append(s["m"])
            mm["full"] = A.build_prompt(mm, shots, "full", fmt, rng)
            mm.update(d=d, a_d3=a_d3, a_pr=a_pr, tmat=enc(m), qset=enc([m[2]]), shots_enc=[enc(s[attr]) for s in shots])
            items.append(mm)
    return items


if __name__ == "__main__":
    import random
    am = ambiguous_matrices()
    print("ambiguous matrices:", len(am), "d=+1:", sum(x[0] == 1 for x in am), "d=-1:", sum(x[0] == -1 for x in am))
    for attr in A.NUMERIC:
        its = v2_items(random.Random(7), attr)
        bad = sum({tuple(r) for r in A._decode(s)} == {tuple(r) for r in A._decode(i["tmat"])} for i in its for s in i["shots_enc"])
        print(attr, len(its), "items,", len({i['tmat'] for i in its}), "matrices, d=+1", sum(i["d"] == 1 for i in its),
              "| shots sharing the query row set:", bad)
