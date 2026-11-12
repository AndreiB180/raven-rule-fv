#!/bin/bash
# server B: queue.sh <card> <model> <steps...>  - waits until the model's download is verified (dl_models.log), then
# waits for the card to be empty (gpu_run.sh WAIT=1) and runs the steps.
card=$1; model=$2; shift 2
until cat /data/cogreason/logs/dl_models*.log | grep -q "== $model: ALL OK"; do
  cat /data/cogreason/logs/dl_models*.log | grep -q "== $model: MISMATCH" && { echo "$model: sha256 mismatch, not running"; exit 4; }
  sleep 30
done
cd /data/cogreason/code/04_followup_1111 && WAIT=1 exec ./gpu_run.sh $card ./run_model.sh $model "$@"
