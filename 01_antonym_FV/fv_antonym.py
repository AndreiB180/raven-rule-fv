"""Reproduce the antonym function vector (Todd et al., ICLR 2024) on Qwen2.5-3B.

Pipeline (follows the paper and github.com/ericwtodd/function_vectors):
  1. Split antonym.json like Todd (sklearn, seed 42): train 70% / test 21% / valid 9%.
  2. 10-shot ICL eval on valid and test; keep queries the model answers correctly
     (Todd's "filter set").
  3. Mean output of every attention head at the last token over N clean 10-shot prompts.
  4. Causal indirect effect (CIE): on shuffled-label 10-shot prompts, replace one head's
     last-token output with its mean and measure the increase in P(correct first token).
  5. FV = sum over the top-k heads of o_proj(head mean), i.e. each head's contribution
     to the residual stream.
  6. Add the FV to the output of decoder layer L at the last token; evaluate zero-shot
     ("Q: x\\nA:") and shuffled-label 10-shot accuracy, sweeping L. L is chosen on valid,
     accuracy is reported on test.

Head outputs are read at the input of o_proj, split by query head. Qwen2.5 uses GQA
(16 query heads, 2 KV heads), but the o_proj input is still the concatenation of the
16 query-head outputs, so splitting it into 16 x 128 is correct.

Accuracy = the top-1 next token equals the first token of the target (Todd's metric).
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--n_shots", type=int, default=10)
p.add_argument("--n_mean", type=int, default=100, help="clean prompts for mean head activations")
p.add_argument("--n_cie", type=int, default=50, help="shuffled prompts for CIE")
p.add_argument("--ks", default="5,10,20,40")
p.add_argument("--max_test", type=int, default=0, help="0 = all")
args = p.parse_args()

os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(args.seed)
torch.manual_seed(args.seed)
t0 = time.time()


def log(msg):
    line = f"[{time.time() - t0:7.1f}s] {msg}"
    print(line, flush=True)
    with open(os.path.join(args.out, "log.txt"), "a") as f:
        f.write(line + "\n")


# ---------------- data ----------------
df = pd.DataFrame(json.load(open(args.data)))
train, valid = train_test_split(df, test_size=0.3, random_state=42)
test, valid = train_test_split(valid, test_size=0.3, random_state=42)
train, valid, test = (d.reset_index(drop=True) for d in (train, valid, test))
log(f"split train={len(train)} valid={len(valid)} test={len(test)}")

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0")
model.eval()
cfg = model.config
L, H = cfg.num_hidden_layers, cfg.num_attention_heads
D = cfg.hidden_size // H
layers = model.model.layers
dev = model.device
log(f"model {args.model}: layers={L} heads={H} head_dim={D} kv_heads={cfg.num_key_value_heads}")

BOS = "<|endoftext|>"  # Todd prepends <|endoftext|> for models that add no BOS


def make_prompt(demos, query):
    s = BOS
    for x, y in demos:
        s += f"Q: {x}\nA: {y}\n\n"
    return s + f"Q: {query}\nA:"


def answer_id(prompt, target):
    a = tok(prompt, add_special_tokens=False).input_ids
    b = tok(prompt + " " + target, add_special_tokens=False).input_ids
    assert b[: len(a)] == a, (prompt[-20:], target)
    return b[len(a)]


def sample_demos(shuffle_labels):
    idx = rng.choice(len(train), args.n_shots, replace=False)
    xs = train.input.values[idx].tolist()
    ys = train.output.values[idx].tolist()
    if shuffle_labels:
        ys = list(rng.permutation(ys))
    return list(zip(xs, ys))


def enc(prompts):
    if isinstance(prompts, str):
        prompts = [prompts]
    return tok(prompts, return_tensors="pt", add_special_tokens=False).to(dev)


@torch.no_grad()
def last_logits(prompt, batch=1):
    ids = enc(prompt).input_ids.repeat(batch, 1)
    return model(input_ids=ids).logits[:, -1, :].float()


# ---------------- hooks ----------------
class HeadPatch:
    """o_proj pre-hook. mode 'record': store last-token head outputs.
    mode 'patch': batch element b gets head heads[b] replaced by value[b] at the last token."""

    def __init__(self):
        self.mode, self.layer, self.store, self.heads, self.values = None, None, {}, None, None
        self.handles = [layers[l].self_attn.o_proj.register_forward_pre_hook(self.make(l)) for l in range(L)]

    def make(self, l):
        def fn(module, inp):
            x = inp[0]
            if self.mode == "record":
                self.store[l] = x[:, -1, :].float().view(x.shape[0], H, D).cpu()
            elif self.mode == "patch" and l == self.layer:
                x = x.clone()
                for b, h in enumerate(self.heads):
                    x[b, -1, h * D:(h + 1) * D] = self.values[b]
                return (x,)
        return fn


class AddFV:
    """decoder-layer forward hook: batch element b gets fv added at the last token of layer which[b]."""

    def __init__(self):
        self.fv, self.which = None, None
        self.handles = [layers[l].register_forward_hook(self.make(l)) for l in range(L)]

    def make(self, l):
        def fn(module, inp, out):
            if self.fv is None:
                return
            hs = out[0] if isinstance(out, tuple) else out
            sel = [b for b, w in enumerate(self.which) if w == l]
            if not sel:
                return
            hs = hs.clone()
            hs[sel, -1, :] += self.fv.to(hs.dtype)
            return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
        return fn


hp, af = HeadPatch(), AddFV()

# ---------------- 1. ICL filter ----------------
@torch.no_grad()
def icl_correct(split, shuffle=False):
    ok = []
    for x, y in zip(split.input, split.output):
        pr = make_prompt(sample_demos(shuffle), x)
        ok.append(int(last_logits(pr).argmax(-1).item() == answer_id(pr, y)))
    return np.array(ok)


icl_valid = icl_correct(valid)
icl_test = icl_correct(test)
log(f"10-shot ICL acc: valid={icl_valid.mean():.3f} test={icl_test.mean():.3f}")
fvalid = np.where(icl_valid == 1)[0]
ftest = np.where(icl_test == 1)[0]
if args.max_test:
    ftest = ftest[: args.max_test]

# ---------------- 2. mean head activations ----------------
acc = torch.zeros(L, H, D)
hp.mode = "record"
with torch.no_grad():
    for _ in range(args.n_mean):
        q = valid.iloc[rng.choice(fvalid)]
        model(**enc(make_prompt(sample_demos(False), q.input)))
        for l in range(L):
            acc[l] += hp.store[l][0]
hp.mode = None
mean_act = acc / args.n_mean
log(f"mean head activations from {args.n_mean} clean prompts")

# ---------------- 3. CIE ----------------
cie = torch.zeros(args.n_cie, L, H)
with torch.no_grad():
    for t in range(args.n_cie):
        q = valid.iloc[rng.choice(fvalid)]
        pr = make_prompt(sample_demos(True), q.input)
        tid = answer_id(pr, q.output)
        ids = enc(pr).input_ids
        p0 = torch.softmax(model(input_ids=ids).logits[0, -1].float(), -1)[tid].item()
        hp.mode = "patch"
        hp.heads = list(range(H))
        for l in range(L):
            hp.layer = l
            hp.values = [mean_act[l, h].to(dev, torch.bfloat16) for h in range(H)]
            pr_ = torch.softmax(model(input_ids=ids.repeat(H, 1)).logits[:, -1].float(), -1)[:, tid]
            cie[t, l] = (pr_ - p0).cpu()
        hp.mode = None
        if (t + 1) % 10 == 0:
            log(f"CIE {t + 1}/{args.n_cie}")
cie_mean, cie_std = cie.mean(0), cie.std(0)
rows = [(l, h, cie_mean[l, h].item(), cie_std[l, h].item()) for l in range(L) for h in range(H)]
pd.DataFrame(rows, columns=["layer", "head", "cie_mean", "cie_std"]).to_csv(os.path.join(args.out, "cie.csv"), index=False)
torch.save({"mean_act": mean_act, "cie": cie}, os.path.join(args.out, "acts.pt"))


# ---------------- 4. function vectors ----------------
def build_fv(k):
    top = torch.topk(cie_mean.flatten(), k).indices.tolist()
    heads = [(i // H, i % H, round(cie_mean.flatten()[i].item(), 4)) for i in top]
    fv = torch.zeros(cfg.hidden_size, device=dev)
    for l, h, _ in heads:
        W = layers[l].self_attn.o_proj.weight[:, h * D:(h + 1) * D].float()
        fv += W @ mean_act[l, h].to(dev)
    return fv, heads


# ---------------- 5. evaluation ----------------
@torch.no_grad()
def eval_sweep(split, idxs, fv, shuffled):
    """correct[i, j]: j = 0 no intervention, j = 1 + l intervention at layer l."""
    res = np.zeros((len(idxs), L + 1), dtype=int)
    for i, j in enumerate(idxs):
        q = split.iloc[j]
        pr = make_prompt(sample_demos(True) if shuffled else [], q.input)
        tid = answer_id(pr, q.output)
        af.fv, af.which = fv, [-1] + list(range(L))
        top1 = last_logits(pr, batch=L + 1).argmax(-1).cpu().numpy()
        af.fv = None
        res[i] = (top1 == tid)
    return res


summary = {"model": args.model, "seed": args.seed, "n_shots": args.n_shots,
           "icl_acc_valid": float(icl_valid.mean()), "icl_acc_test": float(icl_test.mean()),
           "n_valid_filtered": int(len(fvalid)), "n_test_filtered": int(len(ftest)), "ks": {}}
sweep_rows = []
for k in [int(s) for s in args.ks.split(",")]:
    fv, heads = build_fv(k)
    zs_v = eval_sweep(valid, fvalid, fv, shuffled=False)
    best_l = int(zs_v[:, 1:].mean(0).argmax())
    zs_t = eval_sweep(test, ftest, fv, shuffled=False)
    sh_t = eval_sweep(test, ftest, fv, shuffled=True)
    for l in range(L):
        sweep_rows.append((k, l, zs_v[:, 1 + l].mean(), zs_t[:, 1 + l].mean(), sh_t[:, 1 + l].mean()))
    summary["ks"][k] = {
        "top_heads": heads, "fv_norm": fv.norm().item(), "best_layer_on_valid": best_l,
        "zs_base_test": zs_t[:, 0].mean(), "zs_fv_test": zs_t[:, 1 + best_l].mean(),
        "zs_fv_test_layer_L/3": zs_t[:, 1 + L // 3].mean(),
        "shuf_base_test": sh_t[:, 0].mean(), "shuf_fv_test": sh_t[:, 1 + best_l].mean(),
    }
    torch.save(fv.cpu(), os.path.join(args.out, f"fv_k{k}.pt"))
    log(f"k={k} best layer(valid)={best_l} | zero-shot test {zs_t[:, 0].mean():.3f} -> {zs_t[:, 1 + best_l].mean():.3f}"
        f" | shuffled 10-shot test {sh_t[:, 0].mean():.3f} -> {sh_t[:, 1 + best_l].mean():.3f}")
pd.DataFrame(sweep_rows, columns=["k", "layer", "zs_valid", "zs_test", "shuf_test"]).to_csv(
    os.path.join(args.out, "layer_sweep.csv"), index=False)

# ---------------- 6. unfiltered zero-shot (all test queries, not only ICL-correct ones) ----------------
k_main = 10
fv, _ = build_fv(k_main)
L_main = summary["ks"][k_main]["best_layer_on_valid"]
zs_all = eval_sweep(test, np.arange(len(test)), fv, shuffled=False)
summary["ks"][k_main]["zs_base_test_unfiltered"] = zs_all[:, 0].mean()
summary["ks"][k_main]["zs_fv_test_unfiltered"] = zs_all[:, 1 + L_main].mean()
log(f"unfiltered zero-shot test (k={k_main}, layer {L_main}): {zs_all[:, 0].mean():.3f} -> {zs_all[:, 1 + L_main].mean():.3f}")

# ---------------- 7. qualitative examples ----------------
templates = ["Q: {x}\nA:", 'The word "{x}", means', "When I think of {x}, I usually think of"]
ex_lines = []
with torch.no_grad():
    for j in ftest[:8]:
        q = test.iloc[j]
        for tpl in templates:
            pr = BOS + tpl.format(x=q.input)
            ids = enc(pr).input_ids
            outs = {}
            for name, use in (("base", False), ("+FV", True)):
                af.fv, af.which = (fv, [L_main]) if use else (None, None)
                g = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=6, do_sample=False,
                                   pad_token_id=tok.eos_token_id)
                af.fv = None
                outs[name] = tok.decode(g[0, ids.shape[1]:]).replace("\n", "\\n")
            ex_lines.append(f"{q.input!r} (target {q.output!r}) | {tpl!r}\n    base: {outs['base']}\n    +FV : {outs['+FV']}")
open(os.path.join(args.out, "examples.txt"), "w").write(f"k={k_main}, layer={L_main}\n\n" + "\n".join(ex_lines) + "\n")

summary["elapsed_s"] = time.time() - t0
summary["gpu"] = torch.cuda.get_device_name(0)
json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2, default=float)
log("done")
