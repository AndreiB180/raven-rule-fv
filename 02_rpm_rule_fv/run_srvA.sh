#!/bin/bash
# 11/08: srv0 is gone; regenerate the frozen vectors on srvA (8xA100-80G) and run the held-out re-evaluation.
#   GPU=<card> ./run_srvA.sh Qwen2.5-7B        rule_fv.py -> prog_succ.py -> stats_eval.py on one card
#   GPUS=a,b   ./run_srvA.sh Qwen2.5-32B       two cards, attribution-patching head selection (same as run_32b.sh on srv0)
#   GPUS=3 FV_DEVICE=cuda:0 FV_MAX_MEMORY=0:76GiB ./run_srvA.sh Qwen2.5-32B   one free 80 GB card (11/09; peak 64 GiB). The
#              11/08 two-card try with caps 48 + 22 GiB had weights offloaded to disk; fvlib.py now refuses that.
# Same arguments as the srv0 runs (see results/<model>/v1_K2/config.json). Only the steps whose files stats_eval.py
# needs are redone; position patching, transplant and Rule-VoE are not (their per-item results are already local).
#   STEPS="v1 v2 eval"   which steps (default all three)
#   EVAL_OUT=stats_eval  output dir of stats_eval.py; EVAL_ARGS passes extra arguments (smoke: "--n_rule 20 --n_prog 10")
set -e
NAME=${1:?model name, e.g. Qwen2.5-3B}
BASE=$HOME/cogreason
M=$BASE/models/$NAME
R=$BASE/results/02_rpm_rule_fv/$NAME
PY=$BASE/.venv/bin/python
cd $BASE/02_rpm_rule_fv
if [ "$NAME" = Qwen2.5-32B ]; then
  export CUDA_VISIBLE_DEVICES=${GPUS:?set GPUS to two cards, e.g. 0,1} FV_DEVICE=${FV_DEVICE:-auto} FV_MAX_MEMORY=${FV_MAX_MEMORY:-0:35GiB,1:35GiB}
  CIE="--cie atp"
else
  export CUDA_VISIBLE_DEVICES=${GPU:?set GPU to a free card}
  CIE=""
fi
ANT=""
[ "$NAME" = Qwen2.5-3B ] && ANT="--antonym_fv $BASE/01_antonym_FV/seed42/fv_k10.pt"   # 3B v1 on srv0 had this control
mkdir -p $R
for s in ${STEPS:-v1 v2 eval}; do
  echo "$(date '+%F %T') step $s"
  case $s in
    v1) $PY rule_fv.py --model $M --out $R/v1_K2 --K 2 --min_acc 0.3 $CIE $ANT ;;
    v2) $PY prog_succ.py --model $M --out $R/v2_prog_succ --v1 $R/v1_K2 $CIE ;;
    eval) $PY stats_eval.py --model $M --v1 $R/v1_K2 --v2 $R/v2_prog_succ --out $R/${EVAL_OUT:-stats_eval} $ANT $EVAL_ARGS ;;
  esac
done
echo "$(date '+%F %T') ALL_DONE"
