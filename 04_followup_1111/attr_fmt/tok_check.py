"""Tokenizer check for the phase-2 prompts (CPU, no model weights): python tok_check.py <model or tokenizer dir> ...

1. Candidate shape words: is " word" a single token?
2. For every task, format (named / pos) and test item: tokens(prompt + answer) == tokens(prompt) + [one answer token],
   with the same BOS handling as fvlib (BOS prepended when the tokenizer has one). This is the property the
   experiments rely on: the model's next token after the prompt is the whole answer.
"""
import os
import sys

from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rpm_attr as A  # noqa: E402

CANDS = ["circle", "square", "triangle", "star", "heart", "diamond", "cross", "pentagon", "hexagon", "oval", "arrow",
         "moon", "ring", "cube", "line", "dot", "box"]

for path in sys.argv[1:]:
    tok = AutoTokenizer.from_pretrained(path)
    name = os.path.basename(path.rstrip("/"))
    single = [w for w in CANDS if len(tok(" " + w, add_special_tokens=False).input_ids) == 1]
    print(f"== {name}: bos={tok.bos_token_id}; single-token ' word': {single}")
    missing = [w for w in A.SHAPES if w not in single]
    print(f"   chosen SHAPES {A.SHAPES}: {'all single tokens' if not missing else 'NOT single: ' + str(missing)}")

    def enc(s):
        ids = tok(s, add_special_tokens=False).input_ids
        return ([tok.bos_token_id] if tok.bos_token_id is not None else []) + ids

    for fmt in ("named", "pos", "named_cs", "pos_cs", "named_sf"):   # 11/11: pos_cs, named_sf added
        bad, n = {}, 0
        for t in A.default_tasks(with_d2=True):
            data, _ = A.build_task_data(t, n=(("test", 30),), mode="simple", fmt=fmt, n_multi_test=10)
            for it in data["test"] + data["test_multi"]:
                for v in ("full", "corrupted", "zero"):
                    p = it[v]
                    if p is None:
                        continue
                    n += 1
                    a, b = enc(p), enc(p + it["answer_tok"])
                    ans = tok(it["answer_tok"], add_special_tokens=False).input_ids
                    if not (len(ans) == 1 and b == a + ans):
                        bad.setdefault(t, []).append((v, repr(p[-25:]), repr(it["answer_tok"]), tok.convert_ids_to_tokens(b[len(a) - 2:])))
        print(f"   format {fmt}: {n} prompts checked, {sum(len(x) for x in bad.values())} fail")
        for t, xs in bad.items():
            print(f"     {t}: {len(xs)} fail, e.g. {xs[0]}")
    it = A.build_task_data("dist3@color", n=(("test", 1),), fmt="named")[0]["test"][0]
    print("   example tokens (named, last 14):", tok.convert_ids_to_tokens(enc(it["full"]))[-14:])
    it = A.build_task_data("dist3@shape", n=(("test", 1),), fmt="named")[0]["test"][0]
    print("   example tokens (named, shape query, last 8):", tok.convert_ids_to_tokens(enc(it["full"] + it["answer_tok"]))[-8:])
    print("   prompt length (tokens, named, K=2):", len(enc(it["full"])), "| pos:",
          len(enc(A.build_task_data("dist3@shape", n=(("test", 1),), fmt="pos")[0]["test"][0]["full"])))
