"""Tokenizer check for the phase-1 prompts (no model weights): python tok_digits.py <model dir> ...
For matrix prompts (rpm_gen), the +k rows of prog_succ.py: tokens(prompt + answer) == tokens(prompt) + [the bare digit
token fvlib uses], with fvlib's BOS handling; and every digit inside the prompt is that same single token."""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02_rpm_rule_fv"))
from transformers import AutoTokenizer  # noqa: E402

import rpm_gen as G  # noqa: E402

for path in sys.argv[1:]:
    tok = AutoTokenizer.from_pretrained(path)
    dig = [tok.convert_tokens_to_ids(str(d)) for d in range(10)]
    print(f"== {os.path.basename(path.rstrip('/'))}: bos={tok.bos_token_id} digit ids={dig} unk={tok.unk_token_id}")
    assert len(set(dig)) == 10 and tok.unk_token_id not in dig
    enc = lambda s: tok(s, add_special_tokens=False).input_ids  # noqa: E731
    rng = random.Random(0)
    n = bad = 0
    lens = set()
    for r in G.RULES + ["copy"]:
        for _ in range(200):
            it = G.gen_copy_item(rng) if r == "copy" else G.gen_item(r, rng)
            shots = [G.gen_copy_item(rng)["matrix"] if r == "copy" else G.gen_matrix(r, rng) for _ in range(2)]
            for v in ("full", "corrupted", "zero"):
                p = G.build_prompt(it, shots, v, rng)
                if p is None:
                    continue
                a = enc(p)
                n += 1
                digs_in = [t for t in a if t in dig]
                want = [dig[int(c)] for c in p if c.isdigit()]
                good = enc(p + str(it["answer"])) == a + [dig[it["answer"]]] and digs_in == want
                bad += not good
                if v == "full":
                    lens.add(len(a))
    for k in (-2, -1, 1, 2):
        for q in range(1, 10):
            if 1 <= q + k <= 9:
                p = "\n".join(f"[{x}] [{x + k}]" for x in range(max(1, 1 - k), min(9, 9 - k) + 1) if x != q) + f"\n[{q}] ["
                n += 1
                bad += enc(p + str(q + k)) != enc(p) + [dig[q + k]]
    print(f"   {n} prompts checked, {bad} fail; full K=2 prompt lengths (tokens, without BOS): {sorted(lens)}")
    it = G.gen_item("distribute_three", rng)
    print("   example tokens:", tok.convert_ids_to_tokens(enc(G.build_prompt(it, [], "full", rng) + str(it["answer"]))))
