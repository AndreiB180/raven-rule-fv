"""Phase-2 behaviour (format choice): full / corrupted / zero-context accuracy per task, format and background.
usage: python behavior_attr.py --model <path> --out <dir> [--fmts named,pos] [--modes simple,multi] [--n 100] [--K 2]
Uses the test split of each task (held-out target matrices). Accuracy = top-1 token over the whole vocabulary equals the
answer token. Writes behavior.csv and log.txt.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from attr_common import A, FV, answer_id, shape_ids, top1_batch

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--fmts", default="named,pos")
p.add_argument("--modes", default="simple,multi")
p.add_argument("--tasks", default=",".join(A.default_tasks(with_d2=True)))
p.add_argument("--n", type=int, default=100)
p.add_argument("--K", type=int, default=2)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
t0 = time.time()


def log(m):
    line = f"[{time.time() - t0:7.1f}s] {m}"
    print(line, flush=True)
    open(os.path.join(args.out, "log.txt"), "a").write(line + "\n")


fv = FV(args.model)
sids = shape_ids(fv)
rows = []
for fmt in args.fmts.split(","):
    for mode in args.modes.split(","):
        for t in args.tasks.split(","):
            data, _ = A.build_task_data(t, n=(("test", args.n),), mode=mode, K=args.K, fmt=fmt, seed=args.seed)
            its = data["test"]
            tids = [answer_id(fv, it, sids) for it in its]
            full = top1_batch(fv, [it["full"] for it in its])
            cor_its = [(it, tid) for it, tid in zip(its, tids) if it["corrupted"] is not None]
            cor = top1_batch(fv, [it["corrupted"] for it, _ in cor_its])
            zero = top1_batch(fv, [it["zero"] for it in its])
            r = {"fmt": fmt, "mode": mode, "K": args.K, "task": t, "n": len(its),
                 "full": float(np.mean([a == b for a, b in zip(full, tids)])),
                 "corrupted": float(np.mean([a == tid for a, (_, tid) in zip(cor, cor_its)])) if cor_its else np.nan,
                 "zero": float(np.mean([a == b for a, b in zip(zero, tids)]))}
            # what the full-context errors are: copy of the cell to the left, or another digit / shape
            left = [it["m"][it["attr"]][2][1] for it in its]
            left_ids = [(sids[v] if it["attr"] == "shape" else fv.digit_ids[v]) for it, v in zip(its, left)]
            r["full_err_copy_left"] = float(np.mean([a == l and a != b for a, l, b in zip(full, left_ids, tids)]))
            rows.append(r)
            log(f"{fmt} {mode} K={args.K} {t}: full={r['full']:.2f} corrupted={r['corrupted']:.2f} zero={r['zero']:.2f} "
                f"(full errors copying the left cell: {r['full_err_copy_left']:.2f})")
            pd.DataFrame(rows).to_csv(os.path.join(args.out, "behavior.csv"), index=False)
log("done")
