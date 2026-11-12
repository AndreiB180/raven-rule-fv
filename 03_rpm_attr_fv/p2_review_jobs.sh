#!/bin/bash
# GPU follow-ups of the 11/10 review, each job through the queue (gpu_run.sh auto):
#   (a) E4 v2 (all 24 ambiguous matrices per attribute, d balanced, shots without the query's row set) for 3B, 7B, Llama
#       -> <model>/main/e4v2/
#   (b) 14B, 32B: head means and exact CIE maps of the main run, top k = 20 / 40 heads, layer chosen again, E3 + E3b
#       -> <model>/k20, <model>/k40
#   (c) frozen vectors of the main run, test prompts without cue rows, E3 + E3b -> <model>/nocue   (3B, 7B, Llama)
BASE=$HOME/cogreason
PY=$BASE/.venv/bin/python
RR=/data/cogreason/results/03_rpm_attr_fv
cd $BASE/03_rpm_attr_fv
L=$BASE/logs
common="--cie exact --fmt named --K 2 --swap_fmt named_cs --alphas 1,2,3 --skip_selfcheck"
for m in Qwen2.5-3B Qwen2.5-7B Meta-Llama-3.1-8B; do
  s=$(echo $m | sed 's/Qwen2.5-//; s/Meta-Llama-3.1-8B/Llama8B/')
  setsid nohup ../bin/gpu_run.sh auto $PY attr_transplant.py --model $BASE/models/$m --run $RR/$m/main --design v2 \
      --out_sub e4v2 > $L/p2r_e4v2_$s.log 2>&1 < /dev/null &
  sleep 1
done
for m in Qwen2.5-14B Qwen2.5-32B; do
  s=$(echo $m | sed 's/Qwen2.5-//')
  ex=""; [ $m = Qwen2.5-32B ] && ex="env FV_DEVICE=cuda:0 FV_MAX_MEMORY=0:76GiB"
  for k in 20 40; do
    setsid nohup ../bin/gpu_run.sh auto $ex $PY attr_fv.py --model $BASE/models/$m --out $RR/$m/k$k --k $k \
        --state_from $RR/$m/main/fv_state.pt --reuse cie $common > $L/p2r_k${k}_$s.log 2>&1 < /dev/null &
    sleep 1
  done
done
for m in Qwen2.5-3B Qwen2.5-7B Meta-Llama-3.1-8B; do
  s=$(echo $m | sed 's/Qwen2.5-//; s/Meta-Llama-3.1-8B/Llama8B/')
  setsid nohup ../bin/gpu_run.sh auto $PY attr_fv.py --model $BASE/models/$m --out $RR/$m/nocue \
      --state_from $RR/$m/main/fv_state.pt --reuse vectors --no_cue_test $common > $L/p2r_nocue_$s.log 2>&1 < /dev/null &
  sleep 1
done
echo launched
