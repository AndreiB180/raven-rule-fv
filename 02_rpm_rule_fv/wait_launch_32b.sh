#!/bin/bash
# Start run_32b.sh on the two GPUs with the most free memory once their caps (free - 4 GiB each, left for
# activations and for the other users on shared cards) add up to >= 64.5 GiB (32B weights are 61 GiB),
# and the same pair qualifies on two consecutive checks 2 min apart.
# GPU 1 is skipped while the 14B run_scale.sh is alive (it is briefly idle between steps).
cd ~/cogreason/02_rpm_rule_fv
prev=""
while true; do
  busy14=$(pgrep -f "[r]un_scale.sh Qwen2.5-14B" >/dev/null && echo 1 || echo 0)
  pick=$(nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits |
    awk -F", " -v b=$busy14 '!(b==1 && $1==1) {print $1, $2-$3}' | sort -k2 -nr | head -2 |
    awk '{c=$2-4096; i[NR]=$1; m[NR]=c; s+=c} END {if (NR==2 && s>=66048) printf "%s,%s %d,%d", i[1], i[2], m[1], m[2]}')
  echo "$(date -u +%FT%TZ) pick=[$pick] 14b_running=$busy14"
  if [ -n "$pick" ] && [ "${pick%% *}" = "${prev%% *}" ]; then
    gpus=${pick%% *}; caps=${pick##* }
    export FV_MAX_MEMORY="0:$((${caps%%,*}/1024))GiB,1:$((${caps##*,}/1024))GiB"
    echo "launching on GPUS=$gpus FV_MAX_MEMORY=$FV_MAX_MEMORY"
    GPUS=$gpus ./run_32b.sh > run_32b.log 2>&1
    echo "run_32b.sh exited $?"
    exit 0
  fi
  prev=$pick
  sleep 120
done
