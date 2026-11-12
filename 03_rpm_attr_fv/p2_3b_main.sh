#!/bin/bash
# 3B after the format choice (p2_first_3b.sh stopped at the old bf16-vs-bf16 self-check, 11/09): smoke run, then the
# full 3B run through run_attr.sh (attr_fv.py + E4), in one queue slot.
#   setsid nohup ../bin/gpu_run.sh auto ./p2_3b_main.sh > ../logs/p2_3b_main.log 2>&1 < /dev/null &
set -e
BASE=$HOME/cogreason
PY=$BASE/.venv/bin/python
M=$BASE/models/Qwen2.5-3B
R=/data/cogreason/results/03_rpm_attr_fv/Qwen2.5-3B
cd $BASE/03_rpm_attr_fv
eval "$(cat $R/chosen_format.txt)"
echo "$(date '+%F %T') smoke attr_fv.py on GPU $CUDA_VISIBLE_DEVICES ($FMT, K=$K)"
rm -rf $R/smoke
$PY attr_fv.py --model $M --out $R/smoke --cie exact --also_atp --fmt $FMT --K $K --swap_fmt ${FMT}_cs \
    --tasks dist3@size,dist3@color,const@shape,prog+1@size,prog+1@color \
    --n_train 30 --n_valid 40 --n_test 12 --n_multi_test 6 --n_mean 12 --n_cie 4 --n_layer 8
$PY attr_transplant.py --model $M --run $R/smoke --n 6 --alphas 1,3 --fmt $FMT --K $K
echo "$(date '+%F %T') SMOKE_OK"
rm -rf $R/main
./run_attr.sh Qwen2.5-3B
