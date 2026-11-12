| | 3B | 7B | 14B | 32B |
|---|---|---|---|---|
| full acc constant | 1.00 | 1.00 | 1.00 | 1.00 |
| full acc progression | 0.90 | 0.98 | 0.99 | 1.00 |
| full acc distribute_three | 1.00 | 1.00 | 1.00 | 1.00 |
| full acc arithmetic | 0.35 | 0.27 | 0.37 | 0.36 |
| constant: none | 0.01 | 0.02 | 0.03 | 0.01 |
| constant: own FV | 0.99 | 0.90 | 0.80 | 0.10 |
| constant: own FV, shared heads | 0.98 | 0.90 | 0.71 | 0.42 |
| constant: random heads | 0.01 | 0.05 | 0.04 | 0.01 |
| constant: best other vector | 0.01 | 0.10 | 0.07 | 0.03 |
| distribute_three: none | 0.23 | 0.46 | 0.40 | 0.41 |
| distribute_three: own FV | 0.87 | 0.86 | 0.86 | 0.79 |
| distribute_three: own FV, shared heads | 0.83 | 0.90 | 0.85 | 0.79 |
| distribute_three: random heads | 0.23 | 0.45 | 0.41 | 0.40 |
| distribute_three: best other vector | 0.42 | 0.70 | 0.50 | 0.56 |
| progression: none | 0.18 | 0.30 | 0.29 | 0.28 |
| progression: own FV | 0.31 | 0.47 | 0.39 | 0.32 |
| progression: own FV, shared heads | 0.30 | 0.40 | 0.38 | 0.32 |
| progression: random heads | 0.19 | 0.30 | 0.28 | 0.28 |
| progression: best other vector | 0.23 | 0.35 | 0.35 | 0.34 |
| constant: copy FV | 0.83 | 0.46 | 0.56 | 0.18 |
| prog by d: own (mean of 4 d) | 0.63 | 0.83 | 0.93 | 0.85 |
| prog by d: pooled vector (mean of 4 d) | 0.30 | 0.55 | 0.50 | 0.50 |
| prog by d: none (mean of 4 d) | 0.16 | 0.22 | 0.21 | 0.23 |
| +k vector -> prog, same d (mean) | 0.81 | 0.62 | 0.71 | 0.51 |
| prog vector -> +k, same k (mean) | 0.87 | 0.90 | 0.99 | 0.91 |
| prog vector -> +k, other k (mean) | 0.17 | 0.17 | 0.12 | 0.25 |
| transplant greyed: +dist3 a=2 -> dist3 | 0.99 | 0.97 | 0.95 | 0.89 |
| transplant greyed: +prog a=3 -> prog | 0.86 | 0.86 | 0.84 | 0.86 |
| transplant greyed: random a=3 -> prog | 0.08 | 0.17 | 0.11 | 0.12 |
| transplant K=2: head swap a=0.5 -> prog | 1.00 | 0.99 | 0.55 | 0.38 |
| transplant K=2: head swap a=2 -> prog | 0.96 | 1.00 | 1.00 | 1.00 |
| transplant K=2: best head swap -> prog | 1.00 | 1.00 | 1.00 | 1.00 |
| transplant K=2: swap const means (ctrl, max) | 0.00 | 0.00 | 0.03 | 0.00 |
| transplant K=2: random heads (ctrl, max over a<=4) | 0.03 | 0.00 | 0.00 | 0.00 |
| transplant K=2: best diff vector -> prog | 0.87 | 0.94 | 0.97 | 0.99 |
| transplant K=2: +prog a=6 -> prog | 0.60 | 0.86 | 0.61 | 0.84 |
| VoE swap a=0.5: prog fill more surprising | 0.00 | 0.01 | 0.43 | 0.61 |
| VoE swap a=2: prog fill more surprising | 0.00 | 0.00 | 0.00 | 0.00 |
| VoE swap a=2: median bits, dist3 fill / prog fill | 11.0 / 0.0 | 9.1 / 0.0 | 7.2 / 0.1 | 6.3 / 0.1 |
| VoE none: median bits, dist3 fill / prog fill | 0.0 / 12.5 | 0.0 / 12.4 | 0.0 / 12.1 | 0.0 / 13.3 |
| k sweep constant: k=10 / 20 / 80 | 0.97 / 1.00 / 1.00 | 0.81 / 0.95 / 0.97 | 0.77 / 0.91 / 0.96 | 0.07 / 0.51 / 0.63 |
| k sweep copy: k=10 / 20 / 80 | 0.79 / 0.95 / 0.99 | 0.01 / 0.31 / 0.96 | 0.08 / 0.63 / 0.81 | 0.00 / 0.54 / 0.75 |
| k sweep distribute_three: k=10 / 20 / 80 | 0.89 / 0.91 / 0.97 | 0.85 / 0.87 / 0.89 | 0.79 / 0.87 / 0.95 | 0.81 / 0.81 / 0.95 |
| constant: layer where final token >= 0.5 | 22/36 (0.61) | 17/28 (0.61) | 29/48 (0.60) | 47/64 (0.73) |
| progression: layer where final token >= 0.5 | 25/36 (0.69) | 20/28 (0.71) | 31/48 (0.65) | 47/64 (0.73) |
| distribute_three: layer where final token >= 0.5 | 25/36 (0.69) | 18/28 (0.64) | 29/48 (0.60) | 47/64 (0.73) |
