# 04 Follow-up experiments (E-A to E-G, R1 to R9)

Follow-up runs on the frozen stage-1 and stage-2 vectors, plus stage 1 on three more models (Qwen2.5-0.5B, 1.5B,
Mistral-7B-v0.3). The scripts import `fvlib.py` and `rpm_gen.py` from `../02_rpm_rule_fv`.

| Label | Question | GPU script | Statistics | Summary |
|---|---|---|---|---|
| E-A | Are the heads behind a rule vector necessary (ablation)? | `ea_ablate.py` | `stats_ea.py` | `results/EA_summary.md` |
| E-B | Is the distribute-three vector a generic "fill in the missing element" operation? | `eb_missing.py` | `stats_eb.py` | `results/EB_summary.md` |
| E-C | Rule transplant with vectors extracted only from the +k task | `ec_transplant_plus.py` | `stats_ec.py` | `results/EC_summary.md` |
| E-D | Geometry of the frozen vectors | `ed_dump.py` | `stats_ed.py` | `results/ED_summary.md` |
| E-E, E-F | Stage 1 on Qwen2.5-0.5B / 1.5B and on Mistral-7B-v0.3 | scripts of `../02_rpm_rule_fv` via `run_model.sh` | `stats_ee_ef.py` | `results/EE_EF_summary.md` |
| E-G | Stage 2 with two other prompt formats | `attr_fmt/attr_fv.py` | `attr_fmt/stats_dist3.py` | `results/EG_stats/` |
| R1, R4 | Missing-element vector at the distribute-three layer; items where table lookup is undefined | `r14_eb_layers.py` | `stats_r.py` | `results/R_summary.md` |
| R2, R5 | Other ablation methods and positions; ablating the transplant heads | `r2_ablate_variants.py`, `r5_transplant_ablate.py` | `stats_r.py` | `results/R_summary.md` |
| R3, R6 | Overshooting step vectors with two correction rules fixed beforehand; d = +-2 scan | `r3_overshoot.py` | `stats_r.py` | `results/R_summary.md` |
| R7 | 0.5B at d = +-2, from existing files | none | `stats_r.py` | `results/R_summary.md` |
| R8 | Stage-2 main command for 3B repeated on the follow-up machine | `attr_fmt/attr_fv.py` | `stats_r.py` | `results/R_summary.md`, `results/R8_compare.json` |
| R9 | Set completion against a first-column reading | `r9_firstcol.py` | `stats_r9.py` | `results/R9_summary.md` |

Other files: `fu_common.py` (shared GPU helpers), `stats_common.py` (shared statistics helpers), `tok_digits.py`
(tokenizer check), `selfcheck_compare.py` (item-by-item comparison of two held-out re-tests), `run_model.sh` (one
named step per experiment), `gpu_run.sh` and `queue.sh` (card selection on the machine used), `attr_fmt/` (copy of
the stage-2 scripts with the two extra prompt formats).

`preregistration/` holds the procedure, predictions and decision rules of R1 to R8 and of R9 as they were committed
before the runs (see the root `README.md`).

## Run

Statistics (CPU, from this directory; they read `results/` and rewrite the summaries):

```
python stats_ea.py
python stats_eb.py
python stats_ec.py
python stats_ed.py
python stats_ee_ef.py
python stats_r.py
python stats_r9.py          # reads results/R4_perm3_constructions.csv written by stats_r.py
python attr_fmt/stats_dist3.py results results/EG_stats/pos EG_pos
```

GPU: `./gpu_run.sh <card> ./run_model.sh <model> <steps...>`; the step names and their arguments are in
`run_model.sh`. The script expects `/data/cogreason` with `models/`, `code/`, `results/` and the frozen stage-1
vectors (`*.pt`, not included; regenerate them with `../02_rpm_rule_fv/run_srvA.sh`).

## Outputs

`results/<model>/<experiment>/` with `items.csv.gz` (per item and condition), `meta.json` / `config.json`, and for
the stage-1 runs of the new models the same files as in `../02_rpm_rule_fv/results`. `selfcheck_stats_eval/compare.txt`
is the item-by-item comparison of the held-out re-test on the follow-up machine with the earlier one.
`ED_geometry/vecs.npz` holds the exported vectors that `stats_ed.py` reads.

### Per-item columns

Common columns: `item`; `matrix` (query matrix, rows separated by `|`); `answer`; `cond` or `intervention` (what was
injected or ablated; names are defined in the generating script); `alpha`, `layer`; `lp0`-`lp9` (log probability of
each digit over the full vocabulary); `top_is_digit`; `full_correct` (solved with full context).

- `EA_ablate`, `R2_ablate_variants`: `task` is the rule of the item, `cond` names the ablated head set and replacement.
- `EB_missing`: `target` (item type), `desc`, `variant` (context variant; `full` = full context).
- `R14_eb_layers`: `target`, `lookup_last` / `lookup_first` (answer predicted by a table lookup keyed on the last /
  first cell of the query row, `-1` when undefined).
- `EC_transplant_plus`, `R3_overshoot/items_a`, `R5_transplant_ablate`: `d`, `context`, `a_dist3` and `a_prog` (the two
  candidate answers), `top` (top-1 digit), `follow` (which answer it matches).
- `R9_firstcol`: `construction` (D3 / D1), `q0`, `q1` (query row), `r_*` (answer predicted by each reading, `-1` when
  undefined), `top_cat` (category of the top-1 token).
- `EG_*`, `R8_named_main`, `stats_eval`, `v2_transplant`: as in `../03_rpm_attr_fv/README.md` and
  `../02_rpm_rule_fv/README.md`.
