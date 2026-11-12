"""Pick the phase-2 prompt format from behavior_attr.py's 3B results (rule fixed before seeing the data, 11/09).

usage: python choose_fmt.py <behavior.csv> [K]   -> prints "FMT=<fmt> K=<K>" or exits with code 3
Rule, on the simple items of the 10 main tasks (progression d = +-2 left out):
  a format passes if at least 6 of the 10 tasks have full-context accuracy >= 0.5;
  if both pass: "named" unless "pos" has a mean full-context accuracy more than 5 points higher;
  if one passes: that one; if none passes: exit 3 (caller tries K = 3, then stops).
"""
import sys

import pandas as pd

b = pd.read_csv(sys.argv[1])
K = int(sys.argv[2]) if len(sys.argv) > 2 else 2
main = ["const@size", "const@color", "const@shape", "dist3@size", "dist3@color", "dist3@shape",
        "prog+1@size", "prog+1@color", "prog-1@size", "prog-1@color"]
b = b[(b["mode"] == "simple") & (b.K == K) & b.task.isin(main)]
stat = {}
for fmt, g in b.groupby("fmt"):
    stat[fmt] = (int((g.full >= 0.5).sum()), float(g.full.mean()))
    print(f"# {fmt} K={K}: {stat[fmt][0]}/10 tasks with full >= 0.5, mean full {stat[fmt][1]:.3f}", file=sys.stderr)
ok = {f: s for f, s in stat.items() if s[0] >= 6}
if not ok:
    sys.exit(3)
if len(ok) == 2:
    fmt = "pos" if ok["pos"][1] > ok["named"][1] + 0.05 else "named"
else:
    fmt = next(iter(ok))
print(f"FMT={fmt} K={K}")
