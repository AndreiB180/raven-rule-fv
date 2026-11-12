"""Where is the rule stored? Residual-stream patching clean (full) -> corrupted, per layer and token position.

With K=2 every prompt has the same 79-token layout, and the corrupted prompt differs from the clean one
only in the 8 label digits (third cells of the context rows). For each layer l and position t we
overwrite the corrupted run's residual stream (output of decoder layer l) at t with the clean run's and
read P(answer) at the final token. Normalised recovery = (p_patch - p_cor) / (p_clean - p_cor), computed
on the item means.
  H1 (a summarised rule): from some middle layer on, patching the final token alone recovers the answer.
  H0 (local label vectors, Zheng et al.): recovery stays at the label / row-end positions until the
      layers where the answer itself is read out.
Grouped patches (all labels, row ends, query row, final token, ...) are run at every layer as well.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch

import rpm_gen as G
from fvlib import FV

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--K", type=int, default=2)
p.add_argument("--seed", type=int, default=2)
p.add_argument("--n", type=int, default=40)
p.add_argument("--rules", default="constant,progression,distribute_three,copy")
p.add_argument("--groups_only", action="store_true", help="skip the per-position grid (~10x faster; used for 32B)")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
t0 = time.time()


def log(m):
    line = f"[{time.time() - t0:7.1f}s] {m}"
    print(line, flush=True)
    open(os.path.join(args.out, "log.txt"), "a").write(line + "\n")


fv = FV(args.model)
L = fv.L
rng = random.Random(args.seed)

# residual-stream hook on each decoder layer's output.
# record mode: store the clean run's output of every layer; patch mode: at state["layer"], batch element b
# gets the clean values at positions state["pos"][b]
state = {"layer": None, "record": False, "clean": {}}


def make_hook(l):
    def fn(module, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        if state["record"]:
            state["clean"][l] = hs[0].detach().clone()
            return
        if state["layer"] != l:
            return
        hs = hs.clone()
        src = state["clean"][l].to(hs.dtype)
        for b, pos in enumerate(state["pos"]):
            if pos:
                hs[b, pos, :] = src[pos, :]
        return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
    return fn


for l in range(L):
    fv.layers[l].register_forward_hook(make_hook(l))


def new_item(r):
    return G.gen_copy_item(rng) if r == "copy" else G.gen_item(r, rng)


def shot(r):
    return G.gen_copy_item(rng)["matrix"] if r == "copy" else G.gen_matrix(r, rng)


@torch.no_grad()
def p_answer(ids, tid):
    return torch.softmax(fv.model(input_ids=ids).logits[:, -1].float(), -1)[:, tid].cpu()


rules = args.rules.split(",")
layout = None
res = {}
for r in rules:
    items = []
    while len(items) < args.n:
        it = new_item(r)
        shots = [shot(r) for _ in range(args.K)]
        full = G.build_prompt(it, shots, "full", rng)
        cor = G.build_prompt(it, shots, "corrupted", rng)
        if cor is None:
            continue
        xf, xc = fv.ids(full), fv.ids(cor)
        tid = fv.answer_token(it["answer"])
        if xf.shape != xc.shape or fv.logits(full).argmax(-1).item() != tid:
            continue
        items.append((xf, xc, tid))
    T = items[0][0].shape[1]
    if layout is None:
        toks = [fv.tok.decode([i]) for i in items[0][0][0].tolist()]
        dig = [i for i, s in enumerate(toks) if s.strip().isdigit()]
        n_rows = (len(dig) - 2) // 3
        labels = [dig[3 * k + 2] for k in range(n_rows)]
        rowend = [x + 1 for x in labels]
        qstart = rowend[-1] + 1
        groups = {
            "labels": labels,
            "row_ends": rowend,
            "labels+row_ends": labels + rowend,
            "query_matrix_labels+ends": labels[-2:] + rowend[-2:],
            "shot_labels+ends": labels[:-2] + rowend[:-2],
            "query_row_cells": [dig[-2], dig[-1]],
            "query_row_all_but_last": list(range(qstart, T - 1)),
            "final_token": [T - 1],
            "everything_after_labels_of_query_matrix": list(range(rowend[-1] + 1, T)),
        }
        layout = {"tokens": toks, "labels": labels, "row_ends": rowend, "groups": groups}
        json.dump(layout, open(os.path.join(args.out, "layout.json"), "w"), indent=1)
    gnames = list(layout["groups"])
    P = np.zeros((len(items), L, T))
    PG = np.zeros((len(items), L, len(gnames)))
    pc, pr = np.zeros(len(items)), np.zeros(len(items))
    for n, (xf, xc, tid) in enumerate(items):
        state["record"] = True
        pc[n] = p_answer(xf, tid)[0].item()
        state["record"] = False
        pr[n] = p_answer(xc, tid)[0].item()
        for l in range(L):
            state["layer"] = l
            if not args.groups_only:
                state["pos"] = [[t] for t in range(T)]
                P[n, l] = p_answer(xc.repeat(T, 1), tid).numpy()
            state["pos"] = [layout["groups"][g] for g in gnames]
            PG[n, l] = p_answer(xc.repeat(len(gnames), 1), tid).numpy()
        state["layer"] = None
    res[r] = {"PG": PG, "p_clean": pc, "p_cor": pr} if args.groups_only else {"P": P, "PG": PG, "p_clean": pc, "p_cor": pr}
    den = pc.mean() - pr.mean()
    rec = (PG.mean(0) - pr.mean()) / den
    log(f"{r}: n={len(items)} p_clean={pc.mean():.3f} p_cor={pr.mean():.3f}; final_token recovery by layer: "
        + " ".join(f"{l}:{rec[l, gnames.index('final_token')]:.2f}" for l in range(0, L, 3)))
    log(f"{r}: labels+row_ends recovery by layer: " + " ".join(f"{l}:{rec[l, gnames.index('labels+row_ends')]:.2f}" for l in range(0, L, 3)))
np.savez_compressed(os.path.join(args.out, "patch.npz"), rules=np.array(rules), groups=np.array(list(layout["groups"])),
                    **{f"{r}__{k}": v for r, d in res.items() for k, v in d.items()})
log("done")
