"""Quick check before a long run (11/09): load the model with the current FV_DEVICE / FV_MAX_MEMORY, confirm no weight
is offloaded (fvlib raises otherwise), then run each kind of call once (head means, AtP CIE, build, layer sweep,
batched injection) and print the peak GPU memory.  usage: python smoke_load.py --model <path>
"""
import argparse
import random
import time

import torch

import rpm_gen as G
from fvlib import FV

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
args = p.parse_args()
t0 = time.time()
fv = FV(args.model)
print(f"[{time.time() - t0:6.1f}s] loaded, devices {sorted({str(x.device) for x in fv.model.parameters()})}", flush=True)
rng = random.Random(0)
its = [G.gen_item("constant", rng) for _ in range(2)]
pr = [G.build_prompt(it, [G.gen_matrix("constant", rng) for _ in range(2)], v, rng) for it in its for v in ("full", "corrupted")]
means = fv.head_means([pr[0], pr[2]])
c = fv.cie_atp([pr[1]], [fv.answer_token(its[0]["answer"])], means)
v = fv.build(means, fv.top_heads(c.mean(0), 10))
top = fv.predict_layers(pr[1], v)
tops, probs = fv.predict_vecs(pr[1], [None, v, v * 2], [-1, fv.L // 2, fv.L // 2])
print(f"[{time.time() - t0:6.1f}s] ok: |v|={v.norm():.1f}, layer sweep {len(top)} entries, batch tops {tops}, "
      f"peak {max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 2**30:.1f} GiB", flush=True)
