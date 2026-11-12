# 03 Stage 2: cross-attribute transfer

Text matrices whose cells have three attributes (size and color as digits, shape as a word). A task is a (rule,
attribute) pair such as `dist3@size` or `const@shape`. One vector is extracted per task and injected into the
corrupted test prompts of every task, to see whether a rule vector extracted on one attribute works on another.
Models: Qwen2.5-3B / 7B / 14B / 32B and Llama-3.1-8B.

## Files

- `rpm_attr.py`: item generator, prompt formats, item features. `test_rpm_attr.py`: unit tests. `e4_items.py`:
  ambiguous items for the transplant.
- `attr_common.py`: helpers on top of `../02_rpm_rule_fv/fvlib.py` (prefix cache, CIE).
- `behavior_attr.py`, `choose_fmt.py`, `tok_check.py`, `diag_prefix.py`: format choice on 3B, tokenizer check,
  check of the prefix cache.
- `attr_fv.py`: behaviour (E1), extraction (E2), transfer matrix (E3), swapped-order control (E3b), geometry (E5).
- `attr_transplant.py`: rule transplant across attributes (E4).
- `export_vecs.py`: writes `vecs.npz` from a run's state file.
- `p2_first_3b.sh`, `p2_3b_main.sh`, `run_attr.sh`, `p2_review_jobs.sh`: the commands used. They call a GPU queue
  wrapper (`../bin/gpu_run.sh`) that is not part of this repository; set `CUDA_VISIBLE_DEVICES` and run the inner
  command directly.
- `attr_stats_common.py`, `stats_attr.py`, `stats_dist3.py`: statistics (CPU).

## Run

```
python test_rpm_attr.py
python stats_attr.py results stats            # main run -> stats/
python stats_dist3.py results stats
python stats_attr.py results stats nocue      # other runs: k20, k40, nocue -> stats/<run>/
CUDA_VISIBLE_DEVICES=0 ./run_attr.sh Qwen2.5-7B
```

## Outputs

`results/<model>/<run>/`, with runs `main` (10 heads, alpha 1, 2, 3), `k20` / `k40` (14B and 32B with 20 / 40 heads),
`nocue` (test prompts without cue rows), `main_atp` (14B, heads by attribution patching), `main_a13` (Llama, first run
with alpha 1 and 3), `main/e4v2` (balanced transplant design), and on 3B `behavior_fmt`, `diag_prefix`,
`chosen_format.txt`.

Per run: `config.json`, `summary.json`, `behavior.csv`, `layer_sweep.csv`, `geometry_*.csv`, `vecs.npz` (task
vectors and their layers), `items.csv.gz`, `features.csv.gz`, `transplant.csv`, `transplant_items.csv.gz`.

Tables: `stats/` (main run) and `stats/k20`, `stats/k40`, `stats/nocue`. Start with `stats/dist3_summary.md` and
`stats/stats_attr_tables.md`; `stats/review_tables.md` holds the additional analyses.

### Per-item columns

`items.csv.gz`, one row per test item and condition:

| Column | Meaning |
|---|---|
| `target` | task of the item, `<rule>@<attribute>` |
| `split` | item set: `test`, `test_multi` (multi-rule items), `test_swap` (size and color swapped inside the cell) |
| `item` | item index |
| `cond` | `none`; `fv:<task>` (that task's vector); `loo...` (mean of the same rule's vectors from the other attributes); `random0`-`random2` (random head sets); `randdir` (random direction of the same norm); `mean_all` (mean of all task vectors) |
| `alpha`, `layer` | injection strength and layer |
| `ans_col` | index of the correct answer among the 17 candidates |
| `tmat` | target matrix |
| `full_correct` | whether the model solves the item with full context |
| `correct`, `top`, `top_is_cand`, `top_col` | whether the top-1 token is the answer; top-1 token id; whether it is one of the candidates and which |
| `ans_size`, `ans_color`, `ans_shape`, `left_size`, `left_color`, `left_shape` | attribute values of the answer cell and of the cell to its left |
| `n_cue`, `has_lookup` | number of cue rows in the examples; whether a context row starts with the query row's last value (runs from 10 November on; otherwise in `features.csv.gz`) |
| `lp0`-`lp16` | log probability of the 17 candidates: digits 0-9, then the 7 shape words |

`transplant_items.csv.gz`: `attr`, `item`, `d`, `cond`, `alpha`, `layer`, `pick` (`dist3`, `prog` or `other`: which answer the top-1 digit matches),
`lp_d3`, `lp_pr` (log probability of the distribute-three and the progression answer); `e4v2` adds `tmat` and `qset`.
