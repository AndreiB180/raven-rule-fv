#!/bin/bash
# Same three experiments on another model size: GPU=<free gpu> ./run_scale.sh Qwen2.5-7B
# (rule_fv -> plot_rules, prog_succ, position_patch -> plot_v2, transplant2 -> plot_transplant); results in $R/<model>/
set -e
NAME=$1
M=/data/cogreason/models/$NAME
R=/data/cogreason/results/02_rpm_rule_fv/$NAME
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU to a free card}
cd ~/cogreason/02_rpm_rule_fv
PY=../.venv/bin/python
mkdir -p $R
$PY rule_fv.py --model $M --out $R/v1_K2 --K 2 --min_acc 0.3
$PY plot_rules.py $R/v1_K2
$PY prog_succ.py --model $M --out $R/v2_prog_succ --v1 $R/v1_K2
$PY position_patch.py --model $M --out $R/v2_position_patch
$PY plot_v2.py $R/v2_prog_succ $R/v2_position_patch
$PY transplant2.py --model $M --out $R/v2_transplant --v1 $R/v1_K2 --v2 $R/v2_prog_succ
$PY plot_transplant.py $R/v2_transplant
$PY rule_voe.py --model $M --t2 $R/v2_transplant
echo ALL_DONE
