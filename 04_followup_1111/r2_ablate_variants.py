"""R2 (11/12 follow-up of E-A): does the ablation result depend on mean replacement and on touching only the last token?

Same held-out items as ea_ablate.py (seed 2000; regenerated and checked against EA_ablate/items.csv.gz), same head sets and
the first --n_rand same-layer random sets from EA_ablate/meta.json (v1 rules, k in --ks). Replacement of a head's output
(input of o_proj), for an item of task T:
  mean   mean over shuffled-label prompts of T        zero   zeros
  rcor   the head's actual output on another T item's shuffled-label prompt (two donors: rcor0, rcor1)
  rfull  the head's actual output on another T item's intact prompt (two donors)   [last token only; control]
at the last token (suffix _last) or at every position (suffix _all; prompts of a task have equal length, means and
donors are taken position by position). Means (100 prompts) and 16 donors come from items whose matrices are not test
matrices and that the model solves. Output: items.csv.gz with log P of the ten digits per item x condition.
"""
import argparse
import json
import os
import random

import pandas as pd
import torch

from fu_common import DS, FV, G, Log, heldout_items, key, lp_cols, mstr, prog_matrix, rebuild_v1, rebuild_v2, shots_for

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--v1", required=True)
p.add_argument("--v2", required=True)
p.add_argument("--ea", required=True)
p.add_argument("--out", required=True)
p.add_argument("--ks", default="10,40")
p.add_argument("--n_rand", type=int, default=3)
p.add_argument("--n_mean", type=int, default=100)
p.add_argument("--n_donor", type=int, default=16)
p.add_argument("--tasks", default="constant,distribute_three,copy,prog:-1,prog:+1")
p.add_argument("--max_items", type=int, default=0)
args = p.parse_args()
log = Log(args.out)
ea = json.load(open(os.path.join(args.ea, "meta.json")))
ea_items = pd.read_csv(os.path.join(args.ea, "items.csv.gz"), usecols=["task", "item", "matrix", "cond"])
ea_items = ea_items[ea_items.cond == "clean"].set_index(["task", "item"]).matrix
used1, used2 = rebuild_v1(), rebuild_v2()
fv = FV(args.model)
L, H, D = fv.L, fv.H, fv.D
dt = torch.bfloat16

# ---------- hook: record every position / replace at last token / replace at all positions ----------
st = {"rec": None, "last": None, "all": None}


def hook(l):
    def fn(module, inp):
        x = inp[0]
        if st["rec"] is not None:
            st["rec"][l] = x[0].detach().view(x.shape[1], H, D).to(dt)
            return
        pl, pa = (st["last"] or {}).get(l), (st["all"] or {}).get(l)
        if pl is None and pa is None:
            return
        x = x.clone()
        xv = x.view(x.shape[0], x.shape[1], H, D)
        if pa is not None:
            xv[pa[0], :, pa[1]] = pa[2].to(x.dtype)
        if pl is not None:
            xv[pl[0], -1, pl[1]] = pl[2].to(x.dtype)
        return (x,)
    return fn


for l in range(L):
    fv.layers[l].self_attn.o_proj.register_forward_pre_hook(hook(l))


@torch.no_grad()
def record(prompt):
    st["rec"] = {}
    fv.model(input_ids=fv.ids(prompt))
    out = torch.stack([st["rec"][l] for l in range(L)])       # [L, T, H, D]
    st["rec"] = None
    return out


# ---------- test items: exactly ea_ablate.py's generation ----------
rng = random.Random(ea["args"]["seed"])
tasks = {}
for r in ("constant", "distribute_three", "copy"):
    new_item = (lambda: G.gen_copy_item(rng)) if r == "copy" else (lambda r=r: G.gen_item(r, rng))
    shot_m = (lambda: G.gen_copy_item(rng)["matrix"]) if r == "copy" else (lambda r=r: G.gen_matrix(r, rng))
    tasks[r] = {"rule": r, "new_item": new_item, "shot_m": shot_m, "excl": used1[r][0], "n": ea["args"]["n_rule"]}
for d in DS:
    tasks[f"prog:{d:+d}"] = {"rule": "progression", "new_item": (lambda d=d: G.make_item("progression", prog_matrix(d, rng))),
                             "shot_m": (lambda d=d: prog_matrix(d, rng)), "excl": used2[d][0] | used1["progression"][0], "n": ea["args"]["n_prog"]}


def prompts(tk, it):
    shots = shots_for(it, tk["shot_m"])
    return G.build_prompt(it, shots, "full", rng), G.build_prompt(dict(it, rule=tk["rule"]), shots, "corrupted", rng)


test = {}
for t, tk in tasks.items():
    test[t] = heldout_items(tk["new_item"], tk["excl"], tk["n"])
    for it in test[t]:
        it["full"], it["cor"] = prompts(tk, it)
for t in test:
    for n, it in enumerate(test[t]):
        if mstr(it["matrix"]) != str(ea_items.loc[(t, n)]):
            raise SystemExit(f"test item {t} #{n} differs from EA_ablate")
log("test items identical to EA_ablate (all tasks)")
rng = random.Random(ea["args"]["seed"] + 1)           # donors and means: a separate stream
TASKS = args.tasks.split(",")
ks = [int(k) for k in args.ks.split(",")]
SETS = [f"{r}|k{k}" for r in ("constant", "progression", "distribute_three", "copy") for k in ks if f"{r}|k{k}" in ea["sets"]]
groups = {s: [("fv", [tuple(h) for h in ea["sets"][s]])] + [(f"rand{j}", [tuple(h) for h in ea["rand"][s][j]]) for j in range(args.n_rand)] for s in SETS}
VAR_LAST = ["mean", "zero", "rcor0", "rcor1", "rfull0", "rfull1"]
VAR_ALL = ["mean", "zero", "rcor0", "rcor1"]
names, spec = ["clean"], [None]                        # one row per condition
for s in SETS:
    for gname, hs in groups[s]:
        for v in VAR_LAST:
            names.append(f"{s}|{gname}|{v}_last"), spec.append((hs, v, "last"))
        for v in VAR_ALL:
            names.append(f"{s}|{gname}|{v}_all"), spec.append((hs, v, "all"))
# static index structure per layer and kind: batch rows, heads, source code
SRC = ["mean", "zero", "rcor0", "rcor1", "rfull0", "rfull1"]
idx = {"last": {}, "all": {}}
for b, sp in enumerate(spec):
    if sp is None:
        continue
    hs, v, kind = sp
    for l, h in hs:
        e = idx[kind].setdefault(l, ([], [], []))
        e[0].append(b), e[1].append(h), e[2].append(SRC.index(v))
idx = {kind: {l: tuple(torch.tensor(a, device=fv.dev) for a in e) for l, e in d.items()} for kind, d in idx.items()}
log(f"{len(names)} conditions per item ({len(SETS)} head sets x {1 + args.n_rand} groups x {len(VAR_LAST)} + {len(VAR_ALL)} variants)")

rows, meta = [], {"tasks": {}}
for t in TASKS:
    tk = tasks[t]
    tkeys = {key(i["matrix"]) for i in test[t]}
    T = fv.ids(test[t][0]["full"]).shape[1]
    acc = torch.zeros(L, T, H, D, device=fv.dev, dtype=torch.float32)
    don_cor, don_full, n_ok, tries = [], [], 0, 0
    while n_ok < args.n_mean and tries < 20000:
        tries += 1
        it = tk["new_item"]()
        if it is None or key(it["matrix"]) in tkeys:
            continue
        full, cor = prompts(tk, it)
        if cor is None or fv.logits(full).argmax(-1).item() != fv.answer_token(it["answer"]):
            continue
        assert fv.ids(full).shape[1] == T and fv.ids(cor).shape[1] == T, "prompts of a task must have equal length"
        rc = record(cor)
        acc += rc.float()
        if len(don_cor) < args.n_donor:
            don_cor.append(rc), don_full.append(record(full))
        n_ok += 1
    mean_cor = (acc / n_ok).to(dt)
    zero = torch.zeros_like(mean_cor)
    meta["tasks"][t] = {"n_test": len(test[t]), "n_mean": n_ok, "n_donor": len(don_cor), "T": T}
    log(f"task {t}: {len(test[t])} test items, mean over {n_ok} shuffled prompts, {len(don_cor)} donors, {T} tokens")
    items = test[t][: args.max_items] if args.max_items else test[t]
    for n, it in enumerate(items):
        assert fv.ids(it["full"]).shape[1] == T
        d0, d1 = n % len(don_cor), (n + 1 + n // len(don_cor)) % len(don_cor)
        if d1 == d0:
            d1 = (d0 + 1) % len(don_cor)
        S = [mean_cor, zero, don_cor[d0], don_cor[d1], don_full[d0], don_full[d1]]
        plan = {"last": {}, "all": {}}
        for l, (b, h, sc) in idx["last"].items():
            V = torch.empty(len(b), D, device=fv.dev, dtype=dt)
            for c in range(len(SRC)):
                m = sc == c
                if m.any():
                    V[m] = S[c][l, -1, h[m]]
            plan["last"][l] = (b, h, V)
        for l, (b, h, sc) in idx["all"].items():
            V = torch.empty(len(b), T, D, device=fv.dev, dtype=dt)
            for c in range(4):
                m = sc == c
                if m.any():
                    V[m] = S[c][l][:, h[m]].permute(1, 0, 2)
            plan["all"][l] = (b, h, V)
        st["last"], st["all"] = plan["last"], plan["all"]
        try:
            with torch.no_grad():
                lg = fv.logits(it["full"], batch=len(names))
        finally:
            st["last"] = st["all"] = None
        lp = torch.log_softmax(lg, -1)
        dig = torch.tensor(fv.digit_ids, device=lp.device)
        isd = torch.isin(lg.argmax(-1), dig).cpu().numpy()
        lpd = lp[:, dig].cpu().numpy()
        base = {"task": t, "item": n, "matrix": mstr(it["matrix"]), "answer": it["answer"]}
        for nm, a, b_ in zip(names, lpd, isd):
            rows.append({**base, "cond": nm, **lp_cols(a), "top_is_digit": bool(b_)})
        if it["cor"] is not None:
            with torch.no_grad():
                lgc = fv.logits(it["cor"])
            rows.append({**base, "cond": "corrupted_prompt", **lp_cols(torch.log_softmax(lgc, -1)[0, dig].cpu().numpy()),
                         "top_is_digit": bool(torch.isin(lgc.argmax(-1), dig).item())})
    del acc, don_cor, don_full, mean_cor, zero
    torch.cuda.empty_cache()
    log(f"task {t}: {len(items)} items x {len(names)} conditions done")
pd.DataFrame(rows).to_csv(os.path.join(args.out, "items.csv.gz"), index=False, compression="gzip")
meta.update({"args": vars(args), "model": os.path.basename(args.model.rstrip("/")), "sets": SETS, "n_cond": len(names),
             "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "elapsed_s": __import__("time").time() - log.t0})
json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
log(f"done, {len(rows)} rows")
