# 02 Stage 1: rule vectors on digit matrices

Text matrices of single digits (3 x 3, rules along rows: constant, progression, distribute-three, arithmetic, plus a
copy control task). For each rule a function vector is built from the top-k attention heads by causal indirect effect
and injected into prompts whose context has been corrupted (third cells shuffled). Models: Qwen2.5-3B / 7B / 14B / 32B
and Llama-3.1-8B.

## Files

Generation and method
- `rpm_gen.py`: item generator and rule solver. `test_rpm_gen.py`: its unit tests.
- `fvlib.py`: model loading, head means, CIE (exact and attribution patching), vector construction, injection.

GPU experiments
- `behavior.py`: accuracy with full, corrupted and zero context.
- `rule_fv.py` (run name `v1_K2`): one vector per rule, layer choice, cross-rule recovery matrix.
- `prog_succ.py` (`v2_prog_succ`): progression vectors per step d, and vectors from a +k task; cross-injection.
- `position_patch.py` (`v2_position_patch`): residual-stream patching per layer and position.
- `transplant2.py` (`v2_transplant`): rule transplant on ambiguous items (context follows distribute-three, the query
  row also fits a progression). `rule_voe.py`: per-cell surprisal of the two completions.
- `stats_eval.py` (`stats_eval`): frozen vectors re-tested on held-out items, per item.
- `prog_resplit.py` (`prog_resplit*`): progression with a split disjoint by matrix and balanced over d.
- `k_sweep.py`, `atp_check.py`, `exact_cie_check.py`, `smoke_load.py`, `compare_rerun.py`: number of heads, checks of
  attribution patching against exact CIE, load check, comparison of a re-run with the original run.
- `run_scale.sh`, `run_32b.sh`, `run_32b_rest.sh`, `wait_launch_32b.sh`, `run_srvA.sh`, `run_family.sh`: the commands
  used, per model. Set the paths at the top.

Statistics (CPU, read only `results/`)
- `stats_analysis.py` -> `stats/stats_tables.md`, `stats/stats.json`, `stats/heldout_acc.csv`.
- `stats_prog_resplit.py` -> `stats/prog_resplit.md`, `.json`, `prog_resplit_table.tex`.
- `p7/*.py` -> `stats/p7/<same name>.md` and `.json`: robustness analyses (cue rows, mismatched step, reverse
  transfer, transplant by matrix, alpha curves, normalized specificity, operation fingerprints, vector parameters,
  zero-shot baselines).
- `scale_summary.py`, `family_compare.py`: tables across models.
- `plot_*.py`, `render_raven.py`: figures.

## Run

```
python test_rpm_gen.py
python stats_analysis.py results stats
python stats_prog_resplit.py results/srvA_1108 stats
python -I p7/heldout_v2_strict.py          # any p7 script; defaults to results/ and stats/p7/
GPU=0 ./run_scale.sh Qwen2.5-7B            # GPU; see the script headers
```

`p7/vector_params.py` and `p7/op_fingerprint.py` also read the `log.txt` files of the `srvA_1108` runs, which are not
included in this repository; `vector_params.py` does not run without them, and `op_fingerprint.py` then leaves the
list of non-extracted rules empty.

## Outputs (`results/`)

- `results/v1_K2`, `v2_prog_succ`, `v2_position_patch`, `v2_transplant`, `k_sweep`, `behavior`, `atp_check`: the
  original Qwen2.5-3B runs. `results/Qwen2.5-<size>/`: the same runs for 7B, 14B, 32B.
- `results/srvA_1108/<model>/`: re-run of the vectors on a second machine (`v1_K2`, `v2_prog_succ`; `compare_with_srv0.txt`
  is the comparison with the original run), the held-out re-test (`stats_eval/`), the progression re-split
  (`prog_resplit*/`), and all Llama-3.1-8B runs.
- `scale_summary.csv`, `scale_summary.md`, `k_sweep_all.csv`: summaries across sizes.

### Per-item columns

`stats_eval/items.csv.gz`, one row per item and condition:

| Column | Meaning |
|---|---|
| `task` | `v1` (rule vectors) or `v2` (progression step / +k vectors) |
| `target` | rule of the item, or `prog:<d>` / `plus:<k>` |
| `item` | item index within the target |
| `cond` | `clean_full` = full context, no injection; `none` = corrupted context, no injection; `fv:<rule>`, `shared:<rule>`, `random0`-`random2`, `ctrl:mean_of_rules`, `ctrl:antonym`; for `v2` the name of the injected vector |
| `alpha`, `layer` | injection strength and layer (`-1` when nothing is injected) |
| `answer` | correct digit |
| `matrix` | query matrix, rows separated by `\|` |
| `lp0`-`lp9` | log probability of each digit (over the full vocabulary) |
| `top_is_digit` | whether the top-1 token is a digit |
| `full_correct` | whether the model solves the item with full context |
| `seen_as_shot` | whether the matrix also occurred as an example matrix in extraction prompts |

`prog_resplit*/items.csv.gz` adds `d` and `in_orig_v1` / `in_orig_v2` (matrix was in the original test split);
`items_nc.csv.gz` (examples without cue rows) adds `shots_absd2` and `cue_row`.

`v2_transplant/transplant_items.csv`: `item`, `d`, `context` (corrupted / full K=0 / full K=2), `intervention`,
`alpha`, `p_dist3` and `p_prog` (probability of the distribute-three and the progression answer), `top` (top-1 digit),
`a_dist3`, `a_prog` (the two answers), `follow` (which answer the top-1 matches).
