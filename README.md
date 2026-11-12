# Rule-specific function vectors on text Raven matrices

Code and item-level results for a course project that extracts function vectors (in the sense of Todd et al., ICLR 2024)
for the row rules of text-form Raven's Progressive Matrices and tests, by injection, ablation and transplant, how
specific they are to a rule. Models: Qwen2.5 (0.5B to 32B), Llama-3.1-8B and Mistral-7B-v0.3, all base models.

Team No. 47, Cognitive Reasoning, Peking University, Fall 2026.

Code comments are mostly in English; the text that the statistics scripts write, the result tables (`*.md` under `stats/` and `results/`) and the two preregistration
texts are in Chinese, as they were written.

## Layout

| Directory | What it is | Start with |
|---|---|---|
| `01_antonym_FV/` | Reproduction of the antonym function vector on Qwen2.5-3B (method check) | `01_antonym_FV/README.md`, `fv_antonym.py` |
| `02_rpm_rule_fv/` | Stage 1: rule vectors on digit matrices (constant, progression, distribute-three, arithmetic, copy control); held-out re-test; rule transplant | `02_rpm_rule_fv/README.md`, `stats/stats_tables.md` |
| `03_rpm_attr_fv/` | Stage 2: vectors per (rule, attribute) and cross-attribute transfer on multi-attribute matrices | `03_rpm_attr_fv/README.md`, `stats/dist3_summary.md` |
| `04_followup_1111/` | Follow-up experiments E-A to E-G and R1 to R9 (ablation, missing-element task, +k-only transplant, vector geometry, smaller models, Mistral, format robustness) | `04_followup_1111/README.md`, `results/R_summary.md` |

Each directory has a short `README.md` with its scripts, commands, outputs and the columns of its per-item files.

## Environment

GPU runs used Python 3.10.12, torch 2.7.1+cu126, transformers 4.56.2, accelerate 1.15.0, numpy 2.2.6, pandas 2.3.3,
scipy 1.15.3, scikit-learn 1.7.2, matplotlib 3.10.9, on NVIDIA A100 cards (40 GB and 80 GB). Models are loaded in
bf16. Qwen2.5-32B needs one whole 80 GB card.

The statistics scripts need only numpy, pandas, scipy and matplotlib and run on a CPU.

## Models

Base (non-instruct) checkpoints, downloaded from ModelScope and checked against the published sha256 values:
`Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-1.5B`, `Qwen/Qwen2.5-3B`, `Qwen/Qwen2.5-7B`, `Qwen/Qwen2.5-14B`, `Qwen/Qwen2.5-32B`,
`LLM-Research/Meta-Llama-3.1-8B`, `LLM-Research/Mistral-7B-v0.3` (ModelScope repository names). The run scripts expect
each model in `<base>/models/<name>` with `<name>` as in the `results/` directories (for example `Qwen2.5-3B`,
`Meta-Llama-3.1-8B`, `Mistral-7B-v0.3`).

## Reproducing the results

There are two levels.

**From the saved per-item files (CPU, minutes).** Every table in `stats/` and every `*_summary.md` in
`04_followup_1111/results/` is produced by a statistics script that reads only the files in this repository:

```
cd 02_rpm_rule_fv && python stats_analysis.py results stats
cd 02_rpm_rule_fv && python stats_prog_resplit.py results/srvA_1108 stats
cd 03_rpm_attr_fv && python stats_attr.py results stats
cd 03_rpm_attr_fv && python stats_dist3.py results stats
cd 04_followup_1111 && python stats_ea.py && python stats_eb.py && python stats_ec.py && python stats_ed.py && python stats_ee_ef.py
cd 04_followup_1111 && python stats_r.py && python stats_r9.py
```

The scripts overwrite the shipped tables in place and also write PNG figures, which are not included here.
Regenerated numbers can differ from the shipped files in the last floating-point digits (about 1e-15). Where two
settings tie exactly, the one reported as "best" can change with it; this affects one cell of the exploratory R6
table in `04_followup_1111/results/R_summary.md`.

**From the models (GPU).** The run scripts are the ones that produced the results. They contain the directory layout of
the machines they ran on (`~/cogreason` or `/data/cogreason` holding `models/`, `results/`, `.venv/` and the code), so
set the paths at the top of each script before use:

```
01_antonym_FV/run_seeds.sh                                      # antonym vector, 3 seeds
GPU=0 02_rpm_rule_fv/run_scale.sh Qwen2.5-7B                    # stage 1, one model
GPUS=0,1 02_rpm_rule_fv/run_32b.sh                              # stage 1, 32B (attribution patching for head selection)
GPU=0 02_rpm_rule_fv/run_srvA.sh Qwen2.5-7B                       # frozen vectors + held-out re-test (stats_eval.py)
CUDA_VISIBLE_DEVICES=0 02_rpm_rule_fv/run_family.sh Meta-Llama-3.1-8B
CUDA_VISIBLE_DEVICES=0 03_rpm_attr_fv/run_attr.sh Qwen2.5-7B    # stage 2, one model
04_followup_1111/gpu_run.sh 4 ./run_model.sh Qwen2.5-3B ea ec   # follow-up steps, see run_model.sh for step names
```

Vectors and checkpoints (`*.pt`) are not included; the stage-1 and stage-2 scripts regenerate them from fixed seeds.

Unit tests of the item generators (no model needed): `python 02_rpm_rule_fv/test_rpm_gen.py`,
`python 03_rpm_attr_fv/test_rpm_attr.py`.

## Result files

- Per-item files: `items.csv.gz` (and variants such as `items_nc.csv.gz`, `transplant_items.csv.gz`) in each run
  directory under `*/results/`. One row is one item under one condition, with the log probabilities of the answer
  candidates. Column meanings are in the `README.md` of each experiment directory.
- Run settings: `config.json`, `meta.json`, `args.json`, `summary.json` next to the per-item files.
- Tables: `02_rpm_rule_fv/stats/`, `03_rpm_attr_fv/stats/`, `04_followup_1111/results/*_summary.md`.
- Not included: run logs, figures (PNG), vectors and checkpoints (`*.pt`), model weights.

In result paths, file names and table text, `srv0` and `srvA` are labels for the two machines used for stage 1 and
stage 2 (`srvA_1108` = the re-run of 8 November), and `server B` is the machine used for the follow-up experiments.

## Preregistration

For the two later rounds of follow-up runs, the procedure, predictions and decision rules were committed to the
project's private working repository before the runs started. This public repository has no history, so the committed
text is reproduced verbatim in `04_followup_1111/preregistration/`:

| File | Covers | Private commit | Commit time | Earliest corresponding run |
|---|---|---|---|---|
| `R1-R8_prereg_02325b4.md` | R1 to R8 | `02325b4` | 2026-11-11 21:23:17 +0100 (2026-11-12 04:23:17 +0800) | 2026-11-12 04:24:03 +0800 |
| `R9_prereg_7bff11b.md` | R9 | `7bff11b` | 2026-11-12 03:14:48 +0100 (2026-11-12 10:14:48 +0800) | 2026-11-12 10:15:54 +0800 |

The run start times are those recorded in the project's run notes. The private history can be provided on request.
In the private history, the results of R1 to R8 were committed after `02325b4`, and the R9 script and results after
`7bff11b`. R7 only reads earlier result files; they were looked at after the commit.

The first round of follow-up experiments (E-A to E-G) has no such record: its predictions were not committed
separately before the runs.

## License

No license file is included. All rights reserved for now; contact the authors.
