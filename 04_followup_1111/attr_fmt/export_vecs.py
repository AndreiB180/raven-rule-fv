"""Write <run>/vecs.npz (task names, vectors, layers) from <run>/fv_state.pt, for statistics without .pt files.
usage: python export_vecs.py <run dir> ...   (attr_fv.py writes vecs.npz itself since 11/10)"""
import os
import sys

import numpy as np
import torch

for run in sys.argv[1:]:
    st = torch.load(os.path.join(run, "fv_state.pt"))
    names = list(st["vecs"])
    np.savez(os.path.join(run, "vecs.npz"), names=np.array(names), V=np.stack([st["vecs"][t].float().numpy() for t in names]),
             layer=np.array([st["best_layer"][t] for t in names]))
    print(run, len(names))
