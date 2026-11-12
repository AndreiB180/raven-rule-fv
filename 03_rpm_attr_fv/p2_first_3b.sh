#!/bin/bash
# First GPU slot for phase 2 (3B), one queue slot for everything:
#   1. behaviour in both formats (format choice, rule in choose_fmt.py; K = 3 tried if K = 2 fails; stop if both fail)
#   2. small end-to-end smoke run of attr_fv.py (with its start-up self-checks) and attr_transplant.py
#   3. the full 3B run in the chosen format: attr_fv.py (exact CIE + AtP check, swapped-order control) and E4
# Run through the queue:  setsid nohup ../bin/gpu_run.sh auto ./p2_first_3b.sh > ../logs/p2_first_3B.log 2>&1 < /dev/null &
set -e
BASE=$HOME/cogreason
PY=$BASE/.venv/bin/python
M=$BASE/models/Qwen2.5-3B
R=/data/cogreason/results/03_rpm_attr_fv/Qwen2.5-3B
cd $BASE/03_rpm_attr_fv
mkdir -p $R
echo "$(date '+%F %T') behaviour (format choice) on GPU $CUDA_VISIBLE_DEVICES"
$PY behavior_attr.py --model $M --out $R/behavior_fmt
if CH=$($PY choose_fmt.py $R/behavior_fmt/behavior.csv 2); then :; else
  echo "$(date '+%F %T') K=2 fails the rule, trying K=3"
  $PY behavior_attr.py --model $M --out $R/behavior_fmt_K3 --K 3
  CH=$($PY choose_fmt.py $R/behavior_fmt_K3/behavior.csv 3) || { echo "$(date '+%F %T') FORMAT_FAIL: no format passes with K=2 or K=3"; exit 3; }
fi
eval "$CH"
echo "$(date '+%F %T') chosen: $CH"
echo "$CH" > $R/chosen_format.txt
echo "$(date '+%F %T') smoke attr_fv.py"
rm -rf $R/smoke
$PY attr_fv.py --model $M --out $R/smoke --cie exact --also_atp --fmt $FMT --K $K --swap_fmt ${FMT}_cs \
    --tasks dist3@size,dist3@color,const@shape,prog+1@size,prog+1@color \
    --n_train 30 --n_valid 40 --n_test 12 --n_multi_test 6 --n_mean 12 --n_cie 4 --n_layer 8
echo "$(date '+%F %T') smoke attr_transplant.py"
$PY attr_transplant.py --model $M --run $R/smoke --n 6 --alphas 1,3 --fmt $FMT --K $K
echo "$(date '+%F %T') SMOKE_OK; full 3B run"
rm -rf $R/main
$PY attr_fv.py --model $M --out $R/main --cie exact --also_atp --fmt $FMT --K $K --swap_fmt ${FMT}_cs
$PY attr_transplant.py --model $M --run $R/main --fmt $FMT --K $K
echo "$(date '+%F %T') ALL_DONE"
