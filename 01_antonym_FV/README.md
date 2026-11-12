# 01 Antonym function vector (method check)

Reproduces the antonym function vector of Todd et al. (ICLR 2024) on Qwen2.5-3B, to check the extraction and injection
code before using it on matrix rules.

## Files

- `fv_antonym.py`: split of `antonym.json`, mean head outputs, per-head causal indirect effect (CIE), vector from the
  top-k heads, zero-shot layer sweep.
- `plot.py`: aggregates one or more seed runs (CIE heat map, layer sweep, summary tables).
- `run_seeds.sh`: the command used for seeds 42, 43, 44. Set the model and output paths at the top.
- `antonym.json`: the antonym pairs (from the function-vectors repository of Todd et al.).

## Run

```
python fv_antonym.py --model <path to Qwen2.5-3B> --data antonym.json --out results/seed42 --seed 42 --n_mean 100 --n_cie 50 --ks 5,10,20,40
python plot.py results/seed42 results/seed43 results/seed44 results/agg
```

## Outputs (`results/`)

- `seed<s>/cie.csv`: CIE per layer and head. `seed<s>/layer_sweep.csv`: zero-shot accuracy per injection layer and k.
  `seed<s>/summary.json`: settings and headline numbers. `seed<s>/examples.txt`: sample completions with and without
  the vector.
- `agg/results_by_seed.csv`, `agg/results_summary.csv`: the numbers across seeds.
