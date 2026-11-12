#!/bin/bash
# Qwen2.5-32B on two GPUs: GPUS=a,b ./run_32b.sh
# Same experiments as run_scale.sh, but heads are chosen by attribution patching (--cie atp; exact per-head
# CIE would take ~18 GPU-hours) and position patching uses 20 items per rule.
set -e
NAME=Qwen2.5-32B
M=/data/cogreason/models/$NAME
R=/data/cogreason/results/02_rpm_rule_fv/$NAME
export CUDA_VISIBLE_DEVICES=${GPUS:?set GPUS to two cards, e.g. 1,2} FV_DEVICE=${FV_DEVICE:-auto}   # FV_MAX_MEMORY passes through
cd ~/cogreason/02_rpm_rule_fv
PY=../.venv/bin/python
mkdir -p $R
$PY rule_fv.py --model $M --out $R/v1_K2 --K 2 --min_acc 0.3 --cie atp
$PY plot_rules.py $R/v1_K2
$PY prog_succ.py --model $M --out $R/v2_prog_succ --v1 $R/v1_K2 --cie atp
$PY position_patch.py --model $M --out $R/v2_position_patch --n 20
$PY plot_v2.py $R/v2_prog_succ $R/v2_position_patch
$PY transplant2.py --model $M --out $R/v2_transplant --v1 $R/v1_K2 --v2 $R/v2_prog_succ
$PY plot_transplant.py $R/v2_transplant
$PY rule_voe.py --model $M --t2 $R/v2_transplant
echo ALL_DONE
