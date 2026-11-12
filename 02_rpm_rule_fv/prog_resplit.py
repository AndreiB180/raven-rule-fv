"""P1 (11/09): progression with a split that is disjoint by matrix and balanced over d.

Why: the held-out re-test (stats_eval.py) found the mixed-d progression vector specific on held-out items, but those were
87-88% d = +-1, because rule_fv.py / prog_succ.py had drawn train / valid items with replacement from a small space
(60 progression matrices per d = +-2) and used up most d = +-2 matrices. Here the space is enumerated and split first.

Data
  - every progression matrix (rows [s, s+d, s+2d], three distinct starts, accepted by rpm_gen's own checks), per d in
    {-2, -1, +1, +2}; each d's list is shuffled (--split_seed) and cut into train / valid / test (--frac, per d), so a
    matrix belongs to one split only and every split has all four d in the same proportion;
  - shots (K solved example matrices) come from train matrices only, so a test matrix never appears in any prompt used
    for head means, CIE, layer choice or vector building;
  - v1-style prompts: shots of any d; v2-style prompts: shots of the query's d (as prog_succ.py). Train / valid items are
    drawn with replacement from their matrices, round-robin over d (so the QUERIES are a quarter per d); test items are
    distinct test matrices, at most --n_test_d per d.
  - v1-style shot composition (11/09 review): --v1_shots pool (default, the first runs) draws each shot uniformly from the
    108 train matrices, so only 24/108 = 22% of shots have |d| = 2; --v1_shots uniform_d first draws d uniformly from the
    four and then a train matrix of that d, so about half the shots have |d| = 2, as in rule_fv.py, whose shot pool comes
    from gen_matrix (d uniform; seed-0 replay: 52% of train / valid shots with |d| = 2).
Vectors (same procedure as rule_fv.py / prog_succ.py: head means on full prompts the model solves, CIE on corrupted valid
prompts, top-k heads, injection layer chosen on valid corrupted prompts)
  fv:progression         v1-style mixed-d vector (re-extracted)
  prog:<d>               v2-style per-d vectors, own heads; prog:<d>@pooledheads with the pooled heads
  prog:pooled            v2-style pooled vector (mean of the per-d means, heads from the concatenated CIE)
  frozen, from --v1      fv:constant, fv:distribute_three, fv:arithmetic, fv:copy and the original fv:progression
                         (fv:progression_orig; its extraction data overlap this test set, flagged per item)
  controls               ctrl:mean_of_rules (new progression + frozen other rules), 3 random head sets (same means)
Test (per item: log P of the ten digits under every condition, as stats_eval.py's items.csv.gz)
  task v1  v1-style corrupted prompts, alpha 1, all vectors above
  task v2  v2-style corrupted prompts, alpha 1 and 3, progression vectors and random heads
  - cue rows (11/09 review, SI-7): corruption only shuffles third cells, so a shot row whose first two cells equal the query
    row's keeps them and shows a wrong third cell. Every test item records whether it has such a row (cue_row; shots also
    in test_shots.json). --no_cue_shots adds a second test set on the same test matrices whose shots avoid every train
    matrix containing such a row (separate random stream, so the standard data are unchanged), written to items_nc.csv.gz.
  - --from_state <resplit_state.pt>: no extraction; rebuild the same data, load the saved vectors and layers, check them on
    the first 8 standard v1 test items against the run's items.csv.gz, and evaluate only the --no_cue_shots test set
    (writes items_nc.csv.gz, test_shots.json, nc_meta.json, log_nc.txt; never touches the run's other files).
usage: python prog_resplit.py --model <path> --v1 <rule_fv dir> --v2 <prog_succ dir> --out <dir> [--cie atp] [--smoke]
       [--v1_shots uniform_d] [--seed 13] [--data_only] [--no_cue_shots] [--from_state <out>/resplit_state.pt]
"""
import argparse
import itertools
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch

import rpm_gen as G
from fvlib import FV

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--v1", required=True, help="original rule_fv.py run (frozen vectors of the other rules)")
p.add_argument("--v2", default="", help="original prog_succ.py run (only to flag overlaps)")
p.add_argument("--out", required=True)
p.add_argument("--cie", default="exact", choices=["exact", "atp"])
p.add_argument("--K", type=int, default=2)
p.add_argument("--split_seed", type=int, default=11)
p.add_argument("--seed", type=int, default=12)
p.add_argument("--frac", default="0.20,0.15", help="train,valid fraction of each d's matrices; the rest is test")
p.add_argument("--n_test_d", type=int, default=50)
p.add_argument("--n_train", type=int, default=200)
p.add_argument("--n_valid", type=int, default=120)
p.add_argument("--n_mean", type=int, default=100)
p.add_argument("--n_cie", type=int, default=50)
p.add_argument("--d_n_train", type=int, default=120)
p.add_argument("--d_n_valid", type=int, default=80)
p.add_argument("--d_n_cie", type=int, default=40)
p.add_argument("--k", type=int, default=10)
p.add_argument("--smoke", action="store_true", help="tiny numbers, for a first run")
p.add_argument("--v1_shots", default="pool", choices=["pool", "uniform_d"],
               help="v1-style shots: uniform over the train matrices (pool) or d uniform first (uniform_d, as rule_fv.py)")
p.add_argument("--data_only", action="store_true", help="build the data, write data_check.json and stop (no model)")
p.add_argument("--no_cue_shots", action="store_true", help="also test on prompts whose shots have no row starting like the query row")
p.add_argument("--from_state", default="", help="saved resplit_state.pt: skip extraction, evaluate the --no_cue_shots test set only")
args = p.parse_args()
if args.smoke:
    args.n_test_d, args.n_train, args.n_valid, args.n_mean, args.n_cie = 4, 24, 16, 12, 4
    args.d_n_train, args.d_n_valid, args.d_n_cie = 12, 8, 3
os.makedirs(args.out, exist_ok=True)
t0 = time.time()
DS = [-2, -1, 1, 2]
key = lambda m: tuple(map(tuple, m))
mstr = lambda m: "|".join("".join(map(str, r)) for r in m)


def log(m):
    line = f"[{time.time() - t0:7.1f}s] {m}"
    print(line, flush=True)
    open(os.path.join(args.out, "log_nc.txt" if args.from_state else "log.txt"), "a").write(line + "\n")


# ---------- 1. enumerate and split ----------
def all_prog_matrices(d):
    starts = [s for s in range(G.LO, G.HI + 1) if G.ok(s + 2 * d)]
    out = []
    for ss in itertools.permutations(starts, 3):
        m = [[s, s + d, s + 2 * d] for s in ss]
        if G.matrix_rules(m) == ["progression"] and G.matrix_rules(m[:2]) == ["progression"] \
                and len({tuple(r) for r in m}) == 3 and G.make_item("progression", m) is not None:
            out.append(m)
    return out


fr_tr, fr_va = (float(x) for x in args.frac.split(","))
srng = random.Random(args.split_seed)
SPL = {}
for d in DS:
    ms = all_prog_matrices(d)
    srng.shuffle(ms)
    n_tr, n_va = round(fr_tr * len(ms)), round(fr_va * len(ms))
    SPL[d] = {"train": ms[:n_tr], "valid": ms[n_tr:n_tr + n_va], "test": ms[n_tr + n_va:]}
for d in DS:
    ks = {s: {key(m) for m in SPL[d][s]} for s in SPL[d]}
    assert not (ks["train"] & ks["valid"]) and not (ks["train"] & ks["test"]) and not (ks["valid"] & ks["test"])
counts = {f"{d:+d}": {s: len(v) for s, v in SPL[d].items()} for d in DS}
log(f"progression matrices per d and split: {counts}")
if not args.from_state:
    json.dump({f"{d:+d}": {s: [mstr(m) for m in v] for s, v in SPL[d].items()} for d in DS},
              open(os.path.join(args.out, "split.json"), "w"), indent=0)


# ---------- 2. original data, only to flag which matrices the original runs used for extraction / selection ----------
def orig_v1_progression(seed=0, n=(("train", 200), ("valid", 120), ("test", 200)), K=2):
    """Replays rule_fv.py's data generation (as stats_eval.rebuild_v1); returns progression train+valid query keys."""
    rng = random.Random(seed)
    ALL = G.RULES + ["copy"]
    new_item = lambda r: G.gen_copy_item(rng) if r == "copy" else G.gen_item(r, rng)
    shot = lambda r: G.gen_copy_item(rng)["matrix"] if r == "copy" else G.gen_matrix(r, rng)
    pool = {r: [shot(r) for _ in range(300)] for r in ALL}
    first = None
    for r in ALL:
        q = set()
        for split, m in n:
            for i in range(m):
                it = new_item(r)
                shots = rng.sample(pool[r], K)
                pr = [G.build_prompt(it, shots, v, rng) for v in ("full", "corrupted", "zero")]
                if r == "progression" and split == "test" and i == 0:
                    first = pr
                if split != "test":
                    q.add(key(it["matrix"]))
        if r == "progression":
            return q, first


def orig_v2_progression(seed=1, n_tr=120, n_va=80, n_te=120, K=2):
    """Replays prog_succ.py's data generation (as stats_eval.rebuild_v2); returns train+valid query keys over all d."""
    rng = random.Random(seed)

    def prog_matrix(d):
        while True:
            m = G.gen_matrix("progression", rng)
            if m[0][1] - m[0][0] == d:
                return m

    def prog_item(d):
        while True:
            it = G.make_item("progression", prog_matrix(d))
            if it is not None:
                return it

    q, first = set(), {}
    for d in DS:
        for split, m in (("train", n_tr), ("valid", n_va), ("test", n_te)):
            for i in range(m):
                it = prog_item(d)
                shots = [prog_matrix(d) for _ in range(K)]
                pr = [G.build_prompt(dict(it, d=d), shots, v, rng) for v in ("full", "corrupted", "zero")]
                if split == "test" and i == 0:
                    first[f"prog:{d:+d}"] = pr
                if split != "test":
                    q.add(key(it["matrix"]))
    return q, first


used_v1, first_v1 = orig_v1_progression()
ex1 = json.load(open(os.path.join(args.v1, "config.json")))["example"]["progression"]
if first_v1 != [ex1["full"], ex1["corrupted"], ex1["zero"]]:
    raise SystemExit("replayed rule_fv.py data differ from the saved example: seeds or generator changed")
used_v2 = set()
if args.v2:
    used_v2, first_v2 = orig_v2_progression()
    ex2 = json.load(open(os.path.join(args.v2, "config.json")))["example"]
    if any(first_v2[t] != [ex2[t]["full"], ex2[t]["corrupted"], ex2[t]["zero"]] for t in first_v2):
        raise SystemExit("replayed prog_succ.py data differ from the saved examples")
log(f"original runs replayed: v1 used {len(used_v1)} progression matrices for train/valid, v2 {len(used_v2)}; "
    f"of the new test matrices, {sum(key(m) in used_v1 for d in DS for m in SPL[d]['test'])} were v1 train/valid queries, "
    f"{sum(key(m) in used_v2 for d in DS for m in SPL[d]['test'])} v2 ones")

# ---------- 3. items ----------
rng = random.Random(args.seed)
torch.manual_seed(args.seed)
train_pool = [m for d in DS for m in SPL[d]["train"]]


def make(m, d, style):
    it = dict(G.make_item("progression", m), d=d)
    if style == "v1" and args.v1_shots == "uniform_d":
        pick = lambda: rng.choice(SPL[rng.choice(DS)]["train"])     # d uniform over the four first, as rule_fv.py's pool
    else:
        pool = train_pool if style == "v1" else SPL[d]["train"]
        pick = lambda: rng.choice(pool)
    shots = []
    while len(shots) < args.K:
        s = pick()
        if key(s) != key(m):
            shots.append(s)
    for v in ("full", "corrupted", "zero"):
        it[v] = G.build_prompt(it, shots, v, rng)
    it["shots"] = [mstr(s) for s in shots]
    return it


def round_robin(split, n, style, ds=DS):
    return [make(rng.choice(SPL[d][split]), d, style) for i in range(n) for d in [ds[i % len(ds)]]]


data = {"v1": {"train": round_robin("train", args.n_train, "v1"), "valid": round_robin("valid", args.n_valid, "v1")},
        "v2": {d: {"train": round_robin("train", args.d_n_train, "v2", [d]), "valid": round_robin("valid", args.d_n_valid, "v2", [d])}
               for d in DS}}
test_m = {d: rng.sample(SPL[d]["test"], min(args.n_test_d, len(SPL[d]["test"]))) for d in DS}
data["v1"]["test"] = [make(m, d, "v1") for d in DS for m in test_m[d]]
for d in DS:
    data["v2"][d]["test"] = [make(m, d, "v2") for m in test_m[d]]
# leakage check: no test matrix appears as a query or a shot of any train / valid prompt
seen = set()
for its in [data["v1"]["train"], data["v1"]["valid"]] + [data["v2"][d][s] for d in DS for s in ("train", "valid")]:
    for it in its:
        seen.add(mstr(it["matrix"]))
        seen.update(it["shots"])
leak = sum(mstr(m) in seen for d in DS for m in test_m[d])
shot_leak = sum(any(s in {mstr(m) for d in DS for m in test_m[d]} for s in it["shots"])
                for it in data["v1"]["test"] + [i for d in DS for i in data["v2"][d]["test"]])
assert leak == 0 and shot_leak == 0, (leak, shot_leak)
log(f"items: v1 train {len(data['v1']['train'])} valid {len(data['v1']['valid'])} test {len(data['v1']['test'])}; "
    f"v2 per d train {args.d_n_train} valid {args.d_n_valid} test {[len(test_m[d]) for d in DS]}; no test matrix in any "
    f"extraction / selection prompt")
sabsd = lambda st: abs(int(st[1]) - int(st[0]))                      # |d| of a shot written as mstr
shot_mix = {s: float(np.mean([sabsd(x) == 2 for it in data["v1"][s] for x in it["shots"]])) for s in ("train", "valid", "test")}
log(f"v1-style shots ({args.v1_shots}): share with |d| = 2 in train / valid / test = "
    + " / ".join(f"{shot_mix[s]:.3f}" for s in ("train", "valid", "test")))
parse = lambda st: [list(map(int, r)) for r in st.split("|")]
cue_of = lambda it: any(r[:2] == list(it["matrix"][2][:2]) for st in it["shots"] for r in parse(st))
for it in data["v1"]["test"] + [i for d in DS for i in data["v2"][d]["test"]]:
    it["cue"] = cue_of(it)
log("standard test items with a cue row (a shot row starting like the query row): v1 "
    f"{sum(i['cue'] for i in data['v1']['test'])}/{len(data['v1']['test'])}, v2 "
    f"{sum(i['cue'] for d in DS for i in data['v2'][d]['test'])}/{sum(len(data['v2'][d]['test']) for d in DS)}")
data_nc = None
if args.no_cue_shots:
    nrng = random.Random(args.seed + 1000)                      # separate stream: the standard data above stay as they were

    def nc_picker(m, d, style):
        q = list(m[2][:2])
        ok_ = lambda x: key(x) != key(m) and all(list(r[:2]) != q for r in x)
        if style == "v1" and args.v1_shots == "uniform_d":
            byd = {dd: [x for x in SPL[dd]["train"] if ok_(x)] for dd in DS}
            byd = {dd: v for dd, v in byd.items() if v}
            return lambda: nrng.choice(byd[nrng.choice(sorted(byd))])
        pool = [x for x in (train_pool if style == "v1" else SPL[d]["train"]) if ok_(x)]
        return (lambda: nrng.choice(pool)) if pool else None

    def make_nc(m, d, style):
        pick = nc_picker(m, d, style)
        if pick is None:
            return None
        it = dict(G.make_item("progression", m), d=d)
        shots = [pick() for _ in range(args.K)]
        for v in ("full", "corrupted", "zero"):
            it[v] = G.build_prompt(it, shots, v, nrng)
        it["shots"] = [mstr(x) for x in shots]
        it["cue"] = cue_of(it)
        assert not it["cue"]
        return it

    data_nc = {"v1": [make_nc(m, d, "v1") for d in DS for m in test_m[d]],
               "v2": {d: [make_nc(m, d, "v2") for m in test_m[d]] for d in DS}}
    log(f"no-cue test set: v1 {sum(i is not None for i in data_nc['v1'])} items, v2 "
        f"{[sum(i is not None for i in data_nc['v2'][d]) for d in DS]} (same test matrices, shots without a cue row)")
shot_rec = lambda it: None if it is None else [mstr(it["matrix"]), it["shots"], bool(it["cue"])]
test_shots = {"v1_shots": args.v1_shots, "seed": args.seed, "shot_absd2_share": shot_mix,
              "v1_test": [shot_rec(it) for it in data["v1"]["test"]],
              "v2_test": {f"{d:+d}": [shot_rec(it) for it in data["v2"][d]["test"]] for d in DS}}
if data_nc:
    test_shots["v1_test_nc"] = [shot_rec(it) for it in data_nc["v1"]]
    test_shots["v2_test_nc"] = {f"{d:+d}": [shot_rec(it) for it in data_nc["v2"][d]] for d in DS}
if args.data_only:
    json.dump(test_shots, open(os.path.join(args.out, "data_check.json"), "w"))
    raise SystemExit(0)
json.dump(test_shots, open(os.path.join(args.out, "test_shots.json"), "w"))

# ---------- 4. model, behaviour ----------
fv = FV(args.model)
L, H = fv.L, fv.H


def top1(prompt):
    return fv.logits(prompt).argmax(-1).item()


splits_beh = ("test",) if args.from_state else ("train", "valid", "test")
nc_items = ([i for i in data_nc["v1"] if i] + [i for d in DS for i in data_nc["v2"][d] if i]) if data_nc else []
for it in [i for s in splits_beh for i in data["v1"][s]] + [i for d in DS for s in splits_beh for i in data["v2"][d][s]] + nc_items:
    it["tid"] = fv.answer_token(it["answer"])
    it["ok_full"] = top1(it["full"]) == it["tid"]
if nc_items:
    log("no-cue test set, full-context accuracy: v1 " + " ".join(
        f"d={d:+d} {np.mean([i['ok_full'] for i in data_nc['v1'] if i and i['d'] == d]):.2f}" for d in DS) + " | v2 " + " ".join(
        f"d={d:+d} {np.mean([i['ok_full'] for i in data_nc['v2'][d] if i]):.2f}" for d in DS))
beh = []
for style in ("v1", "v2"):
    for d in DS:
        for s in splits_beh:
            its = [i for i in data["v1"][s] if i["d"] == d] if style == "v1" else data["v2"][d][s]
            beh.append({"style": style, "d": d, "split": s, "n": len(its), "full_acc": float(np.mean([i["ok_full"] for i in its]))})
if not args.from_state:
    pd.DataFrame(beh).to_csv(os.path.join(args.out, "behavior.csv"), index=False)
log("full-context accuracy, test: " + " ".join(f"{b['style']} d={b['d']:+d} {b['full_acc']:.2f}" for b in beh if b["split"] == "test"))

cie_fn = fv.cie if args.cie == "exact" else fv.cie_atp


def extract(tr_items, va_items, n_cie, tag):
    tr = [i for i in tr_items if i["ok_full"]][: args.n_mean]
    va = [i for i in va_items if i["ok_full"] and i["corrupted"] is not None]
    means = fv.head_means([i["full"] for i in tr])
    c = cie_fn([i["corrupted"] for i in va[:n_cie]], [i["tid"] for i in va[:n_cie]], means)
    log(f"{tag}: n_mean {len(tr)} (by d {dict(pd.Series([i['d'] for i in tr]).value_counts().sort_index())}), "
        f"n_cie {min(len(va), n_cie)}, max CIE {c.mean(0).max():.3f}")
    return means, c, va


def best_layer(vec, va, tag, sweep):
    hit = np.array([fv.predict_layers(i["corrupted"], vec) for i in va]) == np.array([i["tid"] for i in va])[:, None]
    lay = int(hit[:, 1:].mean(0).argmax())
    for l in range(L):
        sweep.append({"vector": tag, "layer": l, "valid_acc": hit[:, 1 + l].mean(), "base": hit[:, 0].mean(), "n": len(va)})
    log(f"{tag}: valid corrupted {hit[:, 0].mean():.3f} -> best {hit[:, 1:].mean(0).max():.3f} @ layer {lay}")
    return lay


# ---------- 5. vectors ----------
if args.from_state:
    st_ = torch.load(args.from_state)
    vecs = {t: v.to(fv.dev) for t, v in st_["vecs"].items()}
    lay, heads, m1, md = st_["best_layer"], st_["heads"], st_["means_v1"], st_["means_d"]
    m_pool = torch.stack([md[d] for d in DS]).mean(0)
    log(f"loaded {args.from_state}: layers " + ", ".join(f"{t} {l_}" for t, l_ in lay.items() if "@" not in t))
else:
    sweep, vecs, lay, heads, cies_out = [], {}, {}, {}, {}
    m1, c1, va1 = extract(data["v1"]["train"], data["v1"]["valid"], args.n_cie, "fv:progression (v1-style, mixed d)")
    heads["fv:progression"] = fv.top_heads(c1.mean(0), args.k)
    vecs["fv:progression"] = fv.build(m1, heads["fv:progression"])
    lay["fv:progression"] = best_layer(vecs["fv:progression"], va1, "fv:progression", sweep)
    cies_out["fv:progression"] = c1.mean(0)
    md, cd, vad = {}, {}, {}
    for d in DS:
        md[d], cd[d], vad[d] = extract(data["v2"][d]["train"], data["v2"][d]["valid"], args.d_n_cie, f"prog:{d:+d} (v2-style)")
        cies_out[f"prog:{d:+d}"] = cd[d].mean(0)
    m_pool = torch.stack([md[d] for d in DS]).mean(0)
    c_pool = torch.cat([cd[d] for d in DS])
    cies_out["prog:pooled"] = c_pool.mean(0)
    heads["prog:pooled"] = fv.top_heads(c_pool.mean(0), args.k)
    vecs["prog:pooled"] = fv.build(m_pool, heads["prog:pooled"])
    lay["prog:pooled"] = best_layer(vecs["prog:pooled"], [i for d in DS for i in vad[d]], "prog:pooled", sweep)
    for d in DS:
        t = f"prog:{d:+d}"
        heads[t] = fv.top_heads(cd[d].mean(0), args.k)
        vecs[t] = fv.build(md[d], heads[t])
        lay[t] = best_layer(vecs[t], vad[d], t, sweep)
        vecs[t + "@pooledheads"] = fv.build(md[d], heads["prog:pooled"])
        lay[t + "@pooledheads"] = best_layer(vecs[t + "@pooledheads"], vad[d], t + "@pooledheads", sweep)
    pd.DataFrame(sweep).to_csv(os.path.join(args.out, "layer_sweep.csv"), index=False)
    for t, cm in cies_out.items():
        pd.DataFrame([(l, h, cm[l, h].item()) for l in range(L) for h in range(H)], columns=["layer", "head", "cie_mean"]) \
            .to_csv(os.path.join(args.out, f"cie_{t.replace(':', '_')}.csv"), index=False)

s1 = torch.load(os.path.join(args.v1, "fv_state.pt"))
frozen = {f"fv:{r}": (s1["vecs"][r].to(fv.dev), s1["best_layer"][r]) for r in ("constant", "distribute_three", "arithmetic", "copy")
          if r in s1["vecs"]}
frozen["fv:progression_orig"] = (s1["vecs"]["progression"].to(fv.dev), s1["best_layer"]["progression"])
rules_mean = [vecs["fv:progression"]] + [frozen[f"fv:{r}"][0] for r in ("constant", "distribute_three", "arithmetic") if f"fv:{r}" in frozen]
mean_of_rules = torch.stack(rules_mean).mean(0)
g = torch.Generator().manual_seed(args.seed)
rand1 = [[(i // H, i % H) for i in torch.randperm(L * H, generator=g)[: args.k].tolist()] for _ in range(3)]
rand2 = [[(i // H, i % H) for i in torch.randperm(L * H, generator=g)[: args.k].tolist()] for _ in range(3)]
if not args.from_state:
    torch.save({"vecs": {t: v.cpu() for t, v in vecs.items()}, "best_layer": lay, "heads": heads, "means_v1": m1,
                "means_d": md, "cie_v1": c1, "cie_d": cd}, os.path.join(args.out, "resplit_state.pt"))

# ---------- 6. test ----------
rows = []


@torch.no_grad()
def digit_logprobs(prompt, vl, ll):
    n = len(vl)
    fv.add_vec = torch.stack([torch.zeros(fv.hidden, device=fv.dev) if v is None else v.to(fv.dev) for v in vl])
    fv.add_which = [-1 if v is None else l for v, l in zip(vl, ll)]
    lg = fv.logits(prompt, batch=n)
    fv.add_vec = None
    lp = torch.log_softmax(lg, -1)
    top = lg.argmax(-1)
    dig = torch.tensor(fv.digit_ids, device=lp.device)
    return lp[:, dig].cpu().numpy(), torch.isin(top, dig).cpu().numpy()


def record(task, target, n, it, cond, alpha, layer, lp, isdig, rows=rows):
    k_ = key(it["matrix"])
    rows.append({"task": task, "target": target, "item": n, "cond": cond, "alpha": alpha, "layer": layer, "d": it["d"],
                 "shots_absd2": sum(sabsd(x) == 2 for x in it["shots"]),
                 "answer": it["answer"], "matrix": mstr(it["matrix"]), **{f"lp{j}": float(lp[j]) for j in range(10)},
                 "top_is_digit": bool(isdig), "full_correct": bool(it["ok_full"]), "cue_row": bool(it["cue"]),
                 "in_orig_v1": k_ in used_v1, "in_orig_v2": k_ in used_v2})


# v1-style corrupted prompts (alpha 1) and v2-style (same-d shots) corrupted prompts (alpha 1 and 3)
names = ["none", "fv:progression"] + list(frozen) + ["ctrl:mean_of_rules"] + [f"random{j}" for j in range(3)] + \
        [f"prog:{d:+d}" for d in DS] + ["prog:pooled"]
vl = [None, vecs["fv:progression"]] + [v for v, _ in frozen.values()] + [mean_of_rules] + \
     [fv.build(m1, hs) for hs in rand1] + [vecs[f"prog:{d:+d}"] for d in DS] + [vecs["prog:pooled"]]
ll = [-1, lay["fv:progression"]] + [l_ for _, l_ in frozen.values()] + [lay["fv:progression"]] * 4 + \
     [lay[f"prog:{d:+d}"] for d in DS] + [lay["prog:pooled"]]
names2 = [f"prog:{d:+d}" for d in DS] + [f"prog:{d:+d}@pooledheads" for d in DS] + ["prog:pooled", "fv:progression"]
rv2 = [fv.build(m_pool, hs) for hs in rand2]


def run_tests(v1_items, v2_items, out_rows, tag="", v2=True):
    for n, it in enumerate(v1_items):
        if it is None or it["corrupted"] is None:
            continue
        lpf, df = digit_logprobs(it["full"], [None], [-1])
        record("v1", "progression", n, it, "clean_full", 0.0, -1, lpf[0], df[0], out_rows)
        lp, isd = digit_logprobs(it["corrupted"], vl, ll)
        for nm, a, b, l_ in zip(names, lp, isd, ll):
            record("v1", "progression", n, it, nm, 1.0, l_, a, b, out_rows)
    log(f"test{tag} v1-style: {len(v1_items)} items done")
    if not v2:
        return
    for d in DS:
        for n, it in enumerate(v2_items[d]):
            if it is None or it["corrupted"] is None:
                continue
            lpf, df = digit_logprobs(it["full"], [None], [-1])
            record("v2", f"prog:{d:+d}", n, it, "clean_full", 0.0, -1, lpf[0], df[0], out_rows)
            for a in (1.0, 3.0):
                vl2 = [None] + [vecs[t] * a for t in names2] + [v * a for v in rv2]
                ll2 = [-1] + [lay[t] for t in names2] + [lay["prog:pooled"]] * 3
                lp, isd = digit_logprobs(it["corrupted"], vl2, ll2)
                for nm, x, b, l_ in zip(["none"] + names2 + [f"random{j}" for j in range(3)], lp, isd, ll2):
                    record("v2", f"prog:{d:+d}", n, it, nm, a, l_, x, b, out_rows)
        log(f"test{tag} v2-style d={d:+d}: {len(v2_items[d])} items done")


chk = None
if args.from_state:
    # the saved vectors and layers must reproduce the run's own numbers on its first standard test items
    rows_chk = []
    run_tests(data["v1"]["test"][:8], None, rows_chk, " (check)", v2=False)
    old = pd.read_csv(os.path.join(args.out, "items.csv.gz"))
    kk = ["task", "target", "item", "cond", "alpha"]
    mm = pd.DataFrame(rows_chk).merge(old, on=kk, suffixes=("", "_old"))
    chk = float(max(np.abs(mm[f"lp{j}"] - mm[f"lp{j}_old"]).max() for j in range(10)))
    log(f"check against items.csv.gz: {len(mm)} rows matched of {len(rows_chk)}, max |delta log P| = {chk:.2e}")
    if len(mm) != len(rows_chk) or chk > 0.05:
        raise SystemExit("saved state does not reproduce the run's test numbers")
else:
    run_tests(data["v1"]["test"], {d: data["v2"][d]["test"] for d in DS}, rows)
rows_nc = []
if data_nc:
    run_tests(data_nc["v1"], data_nc["v2"], rows_nc, " (no-cue shots)")
    pd.DataFrame(rows_nc).to_csv(os.path.join(args.out, "items_nc.csv.gz"), index=False, compression="gzip")
if args.from_state:
    json.dump({"args": vars(args), "model": os.path.basename(args.model.rstrip("/")), "check_max_abs_delta_logp": chk,
               "n_rows_nc": len(rows_nc), "gpu": torch.cuda.get_device_name(0), "elapsed_s": time.time() - t0},
              open(os.path.join(args.out, "nc_meta.json"), "w"), indent=1)
    log(f"done (from state), {len(rows_nc)} no-cue rows")
    raise SystemExit(0)

pd.DataFrame(rows).to_csv(os.path.join(args.out, "items.csv.gz"), index=False, compression="gzip")
json.dump({"args": vars(args), "model": os.path.basename(args.model.rstrip("/")), "split_counts": counts,
           "v1_shot_absd2_share": shot_mix, "n_rows_nc": len(rows_nc),
           "n_test_per_d": {f"{d:+d}": len(test_m[d]) for d in DS},
           "best_layer": lay, "heads": {t: [list(map(int, h)) for h in hs] for t, hs in heads.items()},
           "norm": {t: float(v.norm()) for t, v in vecs.items()}, "frozen_layers": {t: l_ for t, (_, l_) in frozen.items()},
           "frozen_norm": {t: float(v.norm()) for t, (v, _) in frozen.items()},
           "orig_overlap": {"v1_trainvalid_queries": len(used_v1), "v2_trainvalid_queries": len(used_v2),
                            "test_in_v1": int(sum(key(m) in used_v1 for d in DS for m in test_m[d])),
                            "test_in_v2": int(sum(key(m) in used_v2 for d in DS for m in test_m[d]))},
           "gpu": torch.cuda.get_device_name(0), "elapsed_s": time.time() - t0},
          open(os.path.join(args.out, "meta.json"), "w"), indent=1)
log(f"done, {len(rows)} rows")
