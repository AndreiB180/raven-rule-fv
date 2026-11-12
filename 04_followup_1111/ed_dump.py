"""E-D  Export the frozen vectors of one model to vecs.npz for CPU statistics (stats_ed.py):
names, V (vectors), layer (injection layer), and, when --model is given, U = final-norm weight * unembedding rows of
the ten digit tokens (10 x hidden): U @ v is the vector's direct, first-order effect on the digit logits.
usage: python ed_dump.py --v1 <rule_fv dir> --v2 <prog_succ dir> --out <dir> [--model <path>] [--eb <eb_missing dir>]"""
import argparse
import os

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--model", default="")
p.add_argument("--v1", required=True)
p.add_argument("--v2", required=True)
p.add_argument("--eb", default="")
p.add_argument("--out", required=True)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
s1, s2 = torch.load(os.path.join(args.v1, "fv_state.pt")), torch.load(os.path.join(args.v2, "vecs.pt"))
names, V, lay = [], [], []
for r, v in s1["vecs"].items():
    names.append(f"v1:{r}"), V.append(v.float().cpu().numpy()), lay.append(s1["best_layer"][r])
for r, v in s2["vecs"].items():
    names.append(f"v2:{r}"), V.append(v.float().cpu().numpy()), lay.append(s2["best_layer"][r])
f = os.path.join(args.eb, "missing_state.pt") if args.eb else ""
if f and os.path.exists(f):
    for r, ex in torch.load(f).items():
        names.append(f"eb:{r}"), V.append(ex["vec"].float().cpu().numpy()), lay.append(ex["layer"])
out = {"names": np.array(names), "V": np.stack(V), "layer": np.array(lay)}
if args.model:
    from fu_common import FV
    fv = FV(args.model)
    W = fv.model.get_output_embeddings().weight[fv.digit_ids].float()
    gam = fv.model.model.norm.weight.float()
    out["U"] = (W * gam[None, :]).cpu().numpy()
    out["n_layers"] = np.array(fv.L)
np.savez(os.path.join(args.out, "vecs.npz"), **out)
print(args.out, len(names), "vectors", "with U" if args.model else "no U")
