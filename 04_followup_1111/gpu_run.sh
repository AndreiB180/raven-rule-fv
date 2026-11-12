#!/bin/bash
# server B: run one command on one card, only cards 4-7, only if the card has no process at all (ours or anyone's).
#   gpu_run.sh <card> <command...>      WAIT=1: poll every 60 s until the card is empty instead of failing
# A flock per card keeps two of our own jobs from starting on the same card.
G=${1:?card 4..7}; shift
case $G in 4|5|6|7) ;; *) echo "card $G not allowed (only 4-7)"; exit 2;; esac
exec 9> /data/cogreason/tmp/gpu$G.lock
if ! flock -n 9; then
  [ "${WAIT:-0}" = 1 ] || { echo "card $G: one of our jobs holds the lock"; exit 3; }
  flock 9
fi
while :; do
  uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $G)
  n=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$uuid")
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)
  if [ "$n" = 0 ] && [ "$mem" -lt 200 ]; then break; fi
  [ "${WAIT:-0}" = 1 ] || { echo "card $G busy ($n processes, $mem MiB)"; exit 3; }
  sleep 60
done
echo "$(date '+%F %T') card $G free -> $*"
CUDA_VISIBLE_DEVICES=$G "$@"
