#!/bin/bash
# Phase 2 on srvA, one model per call, always through the GPU queue:
#   setsid nohup ../bin/gpu_run.sh auto ./run_attr.sh Qwen2.5-7B > ../logs/p2_main_7B.log 2>&1 < /dev/null &
# Format and K: the ones chosen on 3B (p2_first_3b.sh writes results/03_rpm_attr_fv/Qwen2.5-3B/chosen_format.txt).
# Head selection: exact CIE for every model (cheap with the prefix cache; about 43 min for the ten 32B tasks with layer
# choice). Reason: phase 1 F5 (32B constant, k=10: AtP 8%, exact CIE 27%). 3B also computes AtP (r 0.92-0.96 with exact
# CIE). A first 14B run with AtP is kept as Qwen2.5-14B/main_atp (11/09): its top-10 heads share 6-10 of 10 with the exact
# run and the same five tasks fail the 20-point gate, so the weak 14B vectors do not come from AtP (32B AtP run stopped).
# 32B needs one whole 80 GB card.
# Injection strengths alpha 1, 2, 3 (larger models need stronger injection; alpha 3 overshoots on 14B).
# Runs attr_fv.py (E1-E3, swapped-order control, E5), then attr_transplant.py (E4). RUN=<name> changes the output dir.
set -e
NAME=${1:?model name}; shift
BASE=$HOME/cogreason
M=$BASE/models/$NAME
RR=/data/cogreason/results/03_rpm_attr_fv
R=$RR/$NAME
cd $BASE/03_rpm_attr_fv
eval "$(cat $RR/Qwen2.5-3B/chosen_format.txt)"          # FMT=..., K=...
: "${FMT:?no chosen format}" "${K:?no chosen K}"
case $NAME in
  Qwen2.5-3B) CIE="--cie exact --also_atp" ;;
  *) CIE="--cie exact" ;;
esac
if [ "$NAME" = Qwen2.5-32B ]; then export FV_DEVICE=cuda:0 FV_MAX_MEMORY=0:76GiB; fi
OUT=$R/${RUN:-main}
mkdir -p $OUT
echo "$(date '+%F %T') $NAME on GPU ${CUDA_VISIBLE_DEVICES:-?}: attr_fv.py $CIE --fmt $FMT --K $K $*"
$BASE/.venv/bin/python attr_fv.py --model $M --out $OUT $CIE --fmt $FMT --K $K --swap_fmt ${FMT}_cs --alphas ${ALPHAS:-1,2,3} "$@"
echo "$(date '+%F %T') E4"
# E4: since 11/10 the balanced design (all 24 ambiguous matrices per attribute, d balanced) into $OUT/e4v2; the 11/09 runs
# used --design legacy (results in $OUT/transplant*.csv*)
$BASE/.venv/bin/python attr_transplant.py --model $M --run $OUT --fmt $FMT --K $K --design v2 --out_sub e4v2
echo "$(date '+%F %T') ALL_DONE"
