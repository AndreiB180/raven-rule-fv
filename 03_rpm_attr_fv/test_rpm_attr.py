"""Unit tests for rpm_attr.py (no model needed): python3 test_rpm_attr.py"""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rpm_attr as A  # noqa: E402
from rpm_attr import G  # noqa: E402

TASKS = A.default_tasks(with_d2=True)
N = (("train", 40), ("valid", 30), ("test", 40))


def attr_rules(attr, rows):
    return A.nominal_rules(rows) if attr == "shape" else G.matrix_rules(rows)


def parse_block(text, fmt):
    """Parse a full matrix block back into {attr: 3x3} (inverse of matrix_text, complete rows only)."""
    m = {a: [] for a in A.ATTRS}
    for line in text.split("\n"):
        cells = line.strip("()").split(") (")
        rows = {a: [] for a in A.ATTRS}
        for c in cells:
            parts = [p.strip() for p in c.split(",")]
            if fmt.startswith("named"):
                vals = dict(p.split(" ", 1) for p in parts)
            else:
                vals = dict(zip(A.ORDERS[fmt], parts))
            rows["size"].append(int(vals["size"]))
            rows["color"].append(int(vals["color"]))
            rows["shape"].append(A.SHAPES.index(vals["shape"]))
        for a in A.ATTRS:
            m[a].append(rows[a])
    return m


class TestMatrices(unittest.TestCase):
    def test_enumerated_matrices_obey_only_their_rule(self):
        for t in TASKS:
            rule, attr, d = A.parse_task(t)
            for m in A.enumerate_matrices(rule, attr, d):
                m = [list(r) for r in m]
                self.assertEqual(attr_rules(attr, m[:2]), [rule], t)
                self.assertEqual(attr_rules(attr, m), [rule], t)
                if attr != "shape":
                    it = G.make_item(rule, m)
                    self.assertIsNotNone(it)
                    self.assertEqual(it["answer"], m[2][2])
                    if d is not None:
                        self.assertEqual(m[0][1] - m[0][0], d)
                        self.assertEqual(it["preds"]["progression"], m[2][2])

    def test_answer_unique_for_shape(self):
        for t in ("const@shape", "dist3@shape"):
            rule, attr, _ = A.parse_task(t)
            for m in A.enumerate_matrices(rule, attr):
                ctx, q, ans = m[:2], m[2][:2], m[2][2]
                if rule == "constant":
                    self.assertTrue(q[0] == q[1] == ans)
                else:
                    s = set(ctx[0])
                    self.assertEqual(s - set(q), {ans})
                    self.assertTrue(all(r[2] != ans for r in ctx))

    def test_ambiguity_checks_reject(self):
        # query row repeats a context row's first two cells -> rejected (numeric, via rpm_gen.make_item)
        self.assertFalse(A.numeric_ok("constant", ((3, 3, 3), (5, 5, 5), (3, 3, 3))))
        # context consistent with two rules is rejected: rows [1,2,3] are progression AND arithmetic, but two such
        # rows cannot share both; a matrix whose full rows break the rule is rejected
        self.assertFalse(A.numeric_ok("progression", ((1, 2, 3), (4, 5, 6), (6, 7, 9)), 1))
        # wrong d
        self.assertFalse(A.numeric_ok("progression", ((1, 2, 3), (4, 5, 6), (6, 7, 8)), -1))
        self.assertTrue(A.numeric_ok("progression", ((1, 2, 3), (4, 5, 6), (6, 7, 8)), 1))
        # shape: constant rows that are not all distinct across rows -> rejected
        self.assertFalse(A.nominal_ok("constant", [[1, 1, 1], [1, 1, 1], [2, 2, 2]]))
        # shape dist3 whose answer repeats the column above -> rejected
        self.assertFalse(A.nominal_ok("distribute_three", [[0, 1, 2], [2, 0, 1], [1, 2, 0][:2] + [1]]))

    def test_splits_disjoint_and_complete(self):
        for t in TASKS:
            rule, attr, d = A.parse_task(t)
            sm = A.split_matrices(t)
            sets = {k: set(v) for k, v in sm.items()}
            self.assertFalse(sets["train"] & sets["valid"], t)
            self.assertFalse(sets["train"] & sets["test"], t)
            self.assertFalse(sets["valid"] & sets["test"], t)
            self.assertEqual(sets["train"] | sets["valid"] | sets["test"], set(A.enumerate_matrices(rule, attr, d)))
            self.assertTrue(all(len(v) > 0 for v in sm.values()), t)
            self.assertEqual(sm, A.split_matrices(t), "deterministic")


class TestItems(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {}
        for fmt in ("named", "pos", "named_cs"):
            for mode in ("simple", "multi"):
                for t in TASKS:
                    cls.data[(fmt, mode, t)] = A.build_task_data(t, n=N, mode=mode, K=2, fmt=fmt, seed=0)

    def test_items_use_their_split_and_shots_from_train(self):
        for (fmt, mode, t), (data, sm) in self.data.items():
            enc = {k: {"|".join("".join(str(v) for v in r) for r in m) for m in ms} for k, ms in sm.items()}
            for split, its in data.items():
                for it in its:
                    self.assertIn(it["tmat"], enc[split], (t, split))
                    for s in it["shots"]:
                        self.assertIn(s, enc["train"], t)
                        self.assertNotEqual(s, it["tmat"])
            test_mats = [it["tmat"] for it in data["test"]]
            if len(sm["test"]) >= len(test_mats):
                self.assertEqual(len(set(test_mats)), len(test_mats), f"test target matrices distinct {t}")

    def test_prompt_stops_right_before_answer(self):
        for (fmt, mode, t), (data, sm) in self.data.items():
            for it in data["test"]:
                full_block = A.matrix_text(it["m"], fmt)
                last = it["full"].split("\n\n")[-1]
                self.assertTrue(full_block.startswith(last + it["answer_tok"]), (t, last, it["answer_tok"]))
                self.assertTrue(it["zero"] in it["full"])
                self.assertTrue(it["full"].endswith(it["zero"]))
                if it["attr"] == "shape":
                    self.assertTrue(it["answer_tok"].startswith(" ") and not it["full"].endswith(" "))
                else:
                    self.assertTrue(it["answer_tok"].isdigit())

    def test_full_prompt_parses_and_obeys(self):
        for (fmt, mode, t), (data, sm) in self.data.items():
            for it in data["test"][:10]:
                blocks = it["full"].split("\n\n")
                self.assertEqual(len(blocks), 3)                       # K = 2 shots + query
                for b in blocks[:-1]:
                    m = parse_block(b, fmt)
                    self.assertEqual(attr_rules(it["attr"], m[it["attr"]]), [it["rule"]], t)
                    if it["d"] is not None:
                        self.assertEqual(m[it["attr"]][0][1] - m[it["attr"]][0][0], it["d"])
                q = parse_block("\n".join(blocks[-1].split("\n")[:2]), fmt)
                self.assertEqual(q[it["attr"]], it["m"][it["attr"]][:2])

    def test_corrupted_breaks_only_the_target(self):
        for (fmt, mode, t), (data, sm) in self.data.items():
            for it in data["test"][:15]:
                if it["corrupted"] is None:
                    continue
                cb, fb = it["corrupted"].split("\n\n"), it["full"].split("\n\n")
                self.assertTrue(cb[-1].split("\n")[-1] == fb[-1].split("\n")[-1])   # query row unchanged
                for k, (c, f) in enumerate(zip(cb, fb)):
                    rows = 3 if k < len(cb) - 1 else 2
                    cm = parse_block("\n".join(c.split("\n")[:rows]), fmt)
                    fm = parse_block("\n".join(f.split("\n")[:rows]), fmt)
                    s = set(fm[it["attr"]][0])
                    for a in A.ATTRS:
                        if a != it["attr"]:
                            self.assertEqual(cm[a], fm[a])
                        else:
                            self.assertEqual([r[:2] for r in cm[a]], [r[:2] for r in fm[a]])
                    for row in cm[it["attr"]]:
                        if it["attr"] == "shape":
                            bad = (it["rule"] == "constant" and len(set(row)) == 1) or \
                                  (it["rule"] == "distribute_three" and set(row) == s and len(set(row)) == 3)
                        else:
                            bad = G.row_obeys(it["rule"], row, s)
                        self.assertFalse(bad, (t, row))

    def test_multi_rules_all_different_and_answer_not_shown(self):
        for (fmt, mode, t), (data, sm) in self.data.items():
            for it in data["test"]:
                if mode == "multi":
                    self.assertEqual(len(set(it["rules"].values())), 3)
                    self.assertNotEqual(it["rules"]["shape"], "progression")
                    for a in A.ATTRS:
                        if a != it["attr"]:
                            self.assertNotEqual(attr_rules(a, it["m"][a]), [it["rule"]])
                            self.assertEqual(attr_rules(a, it["m"][a]), [it["rules"][a]])
                order = A.ORDERS[fmt]
                if it["attr"] != "shape":
                    for a in order[:order.index(it["attr"])]:
                        if a != "shape":
                            self.assertNotEqual(it["m"][a][2][2], it["answer"])

    def test_swapped_order_text(self):
        d, _ = A.build_task_data("dist3@size", n=(("test", 3),), fmt="named_cs")
        it = d["test"][0]
        self.assertTrue(it["full"].split("\n")[0].startswith("(color "))
        self.assertTrue(it["full"].endswith("size "))
        d, _ = A.build_task_data("dist3@color", n=(("test", 3),), fmt="named_cs")
        self.assertTrue(d["test"][0]["full"].split("\n")[-1].endswith("(color "))

    def test_deterministic(self):
        a, _ = A.build_task_data("dist3@size", n=N, seed=0)
        b, _ = A.build_task_data("dist3@size", n=N, seed=0)
        self.assertEqual([i["full"] for i in a["test"]], [i["full"] for i in b["test"]])
        self.assertEqual([i["corrupted"] for i in a["valid"]], [i["corrupted"] for i in b["valid"]])


if __name__ == "__main__":
    random.seed(0)
    unittest.main(verbosity=1)
