#!/bin/bash
# Continuation of run_32b.sh from the position-patching step (10/21): grouped patches only (--groups_only),
# 40 items per rule like the other sizes, then the remaining steps. Same GPUs / memory caps as the first part.
set -e
NAME=Qwen2.5-32B
M=/data/cogreason/models/$NAME
R=/data/cogreason/results/02_rpm_rule_fv/$NAME
export CUDA_VISIBLE_DEVICES=${GPUS:-3,0} FV_DEVICE=auto FV_MAX_MEMORY=${FV_MAX_MEMORY:-0:35GiB,1:35GiB}
cd ~/cogreason/02_rpm_rule_fv
PY=../.venv/bin/python
rm -rf $R/v2_position_patch
$PY position_patch.py --model $M --out $R/v2_position_patch --n 40 --groups_only
$PY plot_v2.py $R/v2_prog_succ $R/v2_position_patch
$PY transplant2.py --model $M --out $R/v2_transplant --v1 $R/v1_K2 --v2 $R/v2_prog_succ
$PY plot_transplant.py $R/v2_transplant
$PY rule_voe.py --model $M --t2 $R/v2_transplant
echo ALL_DONE
