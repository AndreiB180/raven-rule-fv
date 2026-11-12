"""Compare two stats_eval.py items.csv.gz (reference from srvA, new from server B) item by item.
usage: python selfcheck_compare.py <ref items.csv.gz> <new items.csv.gz>"""
import sys

import numpy as np
import pandas as pd

a, b = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
keys = ["task", "target", "item", "cond", "alpha"]
LP = [f"lp{d}" for d in range(10)]
m = a.merge(b, on=keys, suffixes=("_ref", "_new"))
print(f"rows: ref {len(a)}, new {len(b)}, matched {len(m)}; conditions only in ref: {sorted(set(a.cond) - set(b.cond))}, only in new: {sorted(set(b.cond) - set(a.cond))}")
same_item = (m.matrix_ref == m.matrix_new) & (m.answer_ref == m.answer_new)
x, y = m[[c + "_ref" for c in LP]].to_numpy(), m[[c + "_new" for c in LP]].to_numpy()
d = np.abs(x - y)
print(f"same matrix and answer: {same_item.mean():.6f}; layer equal: {(m.layer_ref == m.layer_new).mean():.6f}")
print(f"log-prob columns: bitwise equal rows {np.mean((x == y).all(1)):.6f}; max |diff| {d.max():.3g}; mean |diff| {d.mean():.3g}")
print(f"top-1 digit equal: {np.mean(x.argmax(1) == y.argmax(1)):.6f}; top_is_digit equal: {(m.top_is_digit_ref == m.top_is_digit_new).mean():.6f}; "
      f"full_correct equal: {(m.full_correct_ref == m.full_correct_new).mean():.6f}")
ok = len(m) >= min(len(a), len(b)) * 0.95 and same_item.all() and np.mean(x.argmax(1) == y.argmax(1)) > 0.995
print("SELFCHECK", "PASS" if ok else "FAIL")
