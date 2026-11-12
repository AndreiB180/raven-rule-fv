#!/bin/bash
set -e
cd ~/cogreason/01_antonym_FV
M=/data/cogreason/models/Qwen2.5-3B
R=/data/cogreason/results/01_antonym_FV
for s in 42 43 44; do
  CUDA_VISIBLE_DEVICES=1 HF_HOME=/data/cogreason/cache/hf ../.venv/bin/python fv_antonym.py \
    --model $M --data antonym.json --out $R/seed$s --seed $s --n_mean 100 --n_cie 50 --ks 5,10,20,40
done
../.venv/bin/python plot.py $R/seed42 $R/seed43 $R/seed44 $R/agg
echo ALL_DONE
