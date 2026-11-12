"""Function-vector machinery shared by the rule experiments (same method as 01_antonym_FV).

Head outputs are read at the input of o_proj (concatenation of query-head outputs; correct for
GQA). An FV is the sum over chosen heads of o_proj applied to that head's mean output, and it is
injected by adding it to the output of one decoder layer at the last token.
FV_DEVICE=auto / balanced (environment) spreads the model over all visible GPUs (for 32B), FV_MAX_MEMORY caps each GPU;
vectors are moved to each layer's device inside the hooks.
"""
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class FV:
    def __init__(self, model_path, device=None):
        device = device or os.environ.get("FV_DEVICE", "cuda:0")
        # FV_MAX_MEMORY="0:36GiB,1:28GiB" caps each visible GPU (cards shared with other users)
        mm = os.environ.get("FV_MAX_MEMORY")
        mm = {int(k): v for k, v in (x.split(":") for x in mm.split(","))} if mm else None
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map=device, max_memory=mm)
        # 11/08 on srvA: with too small FV_MAX_MEMORY caps accelerate silently offloaded 32B weights to disk (meta tensors),
        # which ran ~30x slower and then crashed in build(). Refuse to run unless every weight sits on a GPU.
        off = sorted({str(d) for d in getattr(self.model, "hf_device_map", {}).values() if str(d) in ("cpu", "disk", "meta")} |
                     {str(p.device) for p in self.model.parameters() if p.device.type != "cuda"})
        if off:
            raise RuntimeError(f"model partly offloaded to {off}: give the visible GPUs more memory (FV_MAX_MEMORY) or more GPUs")
        self.model.eval()
        for prm in self.model.parameters():         # only activation gradients are ever needed (cie_atp)
            prm.requires_grad_(False)
        c = self.model.config
        # 11/09: other families. Post-norm blocks (OLMo-2, Gemma-2/3) rescale the attention output before the residual
        # add, so a sum of o_proj outputs is not what the layer writes; those are refused rather than silently wrong.
        if c.model_type in ("olmo2", "gemma2", "gemma3", "gemma3_text"):
            raise RuntimeError(f"{c.model_type}: attention output is normalised before the residual add; FV build/inject assume pre-norm")
        self.L, self.H = c.num_hidden_layers, c.num_attention_heads
        self.D = getattr(c, "head_dim", None) or c.hidden_size // self.H   # Qwen2.5: no head_dim in config -> 128
        self.hidden = c.hidden_size
        self.layers = self.model.model.layers
        self.dev = self.model.device
        self.digit_ids = [self.tok.convert_tokens_to_ids(str(d)) for d in range(10)]
        # Llama-3 / Mistral are trained with a BOS token; Qwen2.5 has none (bos_token_id None), so its prompts are unchanged.
        self.bos = self.tok.bos_token_id if os.environ.get("FV_BOS", "1") != "0" else None
        # hook state
        self.mode, self.patch_layer, self.store = None, None, {}
        self.patch_heads, self.patch_vals = None, None
        self.add_vec, self.add_which = None, None
        for l in range(self.L):
            self.layers[l].self_attn.o_proj.register_forward_pre_hook(self._head_hook(l))
            self.layers[l].register_forward_hook(self._add_hook(l))

    # ---------- hooks ----------
    def _head_hook(self, l):
        def fn(module, inp):
            x = inp[0]
            if self.mode == "record":
                self.store[l] = x[:, -1, :].float().view(x.shape[0], self.H, self.D).cpu()
            elif self.mode == "atp":
                self.store[l] = x
                x.register_hook(lambda g, l=l: self.grads.__setitem__(l, g))
            elif self.mode == "patch" and l == self.patch_layer:
                x = x.clone()
                for b, h in enumerate(self.patch_heads):
                    x[b, -1, h * self.D:(h + 1) * self.D] = self.patch_vals[b].to(x.device)
                return (x,)
        return fn

    def _add_hook(self, l):
        def fn(module, inp, out):
            if self.add_vec is None:
                return
            hs = out[0] if isinstance(out, tuple) else out
            sel = [b for b, w in enumerate(self.add_which) if w == l]
            if not sel:
                return
            hs = hs.clone()
            vec = self.add_vec.to(hs.device)
            if vec.dim() == 1:
                hs[sel, -1, :] += vec.to(hs.dtype)
            else:                                  # one vector per batch element
                hs[sel, -1, :] += vec[sel].to(hs.dtype)
            return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
        return fn

    # ---------- basic calls ----------
    def ids(self, prompt):
        x = self.tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
        if self.bos is not None:
            x = torch.cat([torch.tensor([[self.bos]], dtype=x.dtype), x], 1)
        return x.to(self.dev)

    @torch.no_grad()
    def logits(self, prompt, batch=1):
        return self.model(input_ids=self.ids(prompt).repeat(batch, 1)).logits[:, -1, :].float()

    def answer_token(self, digit):
        return self.digit_ids[digit]

    @torch.no_grad()
    def head_means(self, prompts):
        acc = torch.zeros(self.L, self.H, self.D)
        self.mode = "record"
        for p in prompts:
            self.model(input_ids=self.ids(p))
            for l in range(self.L):
                acc[l] += self.store[l][0]
        self.mode = None
        return acc / len(prompts)

    @torch.no_grad()
    def cie(self, prompts, targets, means):
        """CIE[t, l, h] = P(target) after replacing head (l,h)'s last-token output with its mean, minus clean P."""
        out = torch.zeros(len(prompts), self.L, self.H)
        for t, (p, tid) in enumerate(zip(prompts, targets)):
            x = self.ids(p)
            p0 = torch.softmax(self.model(input_ids=x).logits[0, -1].float(), -1)[tid].item()
            self.mode, self.patch_heads = "patch", list(range(self.H))
            for l in range(self.L):
                self.patch_layer = l
                self.patch_vals = [means[l, h].to(self.dev, torch.bfloat16) for h in range(self.H)]
                pr = torch.softmax(self.model(input_ids=x.repeat(self.H, 1)).logits[:, -1].float(), -1)[:, tid]
                out[t, l] = (pr - p0).cpu()
            self.mode = None
        return out

    def cie_atp(self, prompts, targets, means):
        """Attribution-patching estimate of cie(): one forward + backward per prompt.
        CIE[t, l, h] ~ (mean[l, h] - a[l, h]) . dP(target)/da[l, h], a = head output at the last token."""
        out = torch.zeros(len(prompts), self.L, self.H)
        emb = self.model.get_input_embeddings()
        for t, (p, tid) in enumerate(zip(prompts, targets)):
            self.store, self.grads, self.mode = {}, {}, "atp"
            with torch.enable_grad():
                e = emb(self.ids(p)).detach().requires_grad_(True)
                pr = torch.softmax(self.model(inputs_embeds=e).logits[0, -1].float(), -1)[tid]
                pr.backward()
            self.mode = None
            for l in range(self.L):
                a = self.store[l][0, -1].detach().float().view(self.H, self.D)
                g = self.grads[l][0, -1].float().view(self.H, self.D)
                out[t, l] = ((means[l].to(a.device) - a) * g).sum(-1).cpu()
            self.store, self.grads = {}, {}
        return out

    def build(self, means, heads):
        """FV from a list of (layer, head) and per-head mean outputs."""
        v = torch.zeros(self.hidden, device=self.dev)
        for l, h in heads:
            W = self.layers[l].self_attn.o_proj.weight[:, h * self.D:(h + 1) * self.D].float()
            v += (W @ means[l, h].to(W.device)).to(self.dev)
        return v

    @staticmethod
    def top_heads(cie_mean, k):
        H = cie_mean.shape[1]
        idx = torch.topk(cie_mean.flatten(), k).indices.tolist()
        return [(i // H, i % H) for i in idx]

    @torch.no_grad()
    def predict_layers(self, prompt, vec):
        """Top-1 token with no intervention (index 0) and with vec added at each layer (index 1 + l)."""
        self.add_vec, self.add_which = vec, [-1] + list(range(self.L))
        top = self.logits(prompt, batch=self.L + 1).argmax(-1).cpu().tolist()
        self.add_vec = None
        return top

    @torch.no_grad()
    def predict_vecs(self, prompt, vecs, layers):
        """Top-1 token and digit probabilities for a batch of (vec, layer) interventions; vec None = clean."""
        n = len(vecs)
        V = torch.stack([torch.zeros(self.hidden, device=self.dev) if v is None else v.to(self.dev) for v in vecs])
        self.add_vec = V
        self.add_which = [-1 if v is None else l for v, l in zip(vecs, layers)]
        lg = self.logits(prompt, batch=n)
        self.add_vec = None
        probs = torch.softmax(lg, -1)[:, self.digit_ids].cpu()
        return lg.argmax(-1).cpu().tolist(), probs
