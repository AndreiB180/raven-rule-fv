#!/bin/bash
# 11/09 (P3, other model families): the whole first-stage suite on one card, same arguments as Qwen2.5-7B / 14B
# (run_scale.sh on srv0 + stats_eval.py from run_srvA.sh + k_sweep.py; exact CIE, script defaults everywhere).
#   ~/cogreason/bin/gpu_run.sh auto ./run_family.sh Meta-Llama-3.1-8B
#   STEPS="v1 v2 pos tr voe eval ksweep"   which steps, in this order (default all)
# The model must sit in ~/cogreason/models/<name>; results go to results/02_rpm_rule_fv/<name>/.
# fvlib.py adds the tokenizer's BOS token (Llama-3) and reads head_dim from the config; Qwen2.5 is unaffected.
set -e
NAME=${1:?model directory name under models/, e.g. Meta-Llama-3.1-8B}
BASE=$HOME/cogreason
M=$BASE/models/$NAME
R=$BASE/results/02_rpm_rule_fv/$NAME
PY=$BASE/.venv/bin/python
: "${CUDA_VISIBLE_DEVICES:?run through bin/gpu_run.sh, or set CUDA_VISIBLE_DEVICES to a free card}"
cd $BASE/02_rpm_rule_fv
mkdir -p $R
for s in ${STEPS:-v1 v2 pos tr voe eval ksweep}; do
  echo "$(date '+%F %T') step $s on GPU $CUDA_VISIBLE_DEVICES"
  case $s in
    v1)
      $PY rule_fv.py --model $M --out $R/v1_K2 --K 2 --min_acc 0.3
      $PY plot_rules.py $R/v1_K2 ;;
    v2)
      $PY prog_succ.py --model $M --out $R/v2_prog_succ --v1 $R/v1_K2 ;;
    pos)
      $PY position_patch.py --model $M --out $R/v2_position_patch
      $PY plot_v2.py $R/v2_prog_succ $R/v2_position_patch ;;
    tr)
      $PY transplant2.py --model $M --out $R/v2_transplant --v1 $R/v1_K2 --v2 $R/v2_prog_succ
      $PY plot_transplant.py $R/v2_transplant ;;
    voe)
      $PY rule_voe.py --model $M --t2 $R/v2_transplant
      $PY rule_voe.py --model $M --t2 $R/v2_transplant --swap_alpha 2 --tag _a2 ;;
    eval)
      $PY stats_eval.py --model $M --v1 $R/v1_K2 --v2 $R/v2_prog_succ --out $R/stats_eval ;;
    ksweep)
      $PY k_sweep.py --model $M --v1 $R/v1_K2 --out $R/k_sweep ;;
    *)
      echo "unknown step $s"; exit 1 ;;
  esac
done
echo "$(date '+%F %T') ALL_DONE"
