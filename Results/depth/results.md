# Depth study: 1 vs 2 vs 3 stacked layers

Benchmark: 20 test trajectories, 83430 prediction origins (same windows as the LSTM and transformer studies), measured targets only. Mean error in cm, mean ± std over the seeds. The 1-layer models come from Results/lstm/. Time: one network call, batch 1, one CPU thread.

| model | layers | seeds | param. | 0.1 s | 0.5 s | 1 s | 2 s | 5 s | time laptop [ms] | time Raspberry [ms] | weights [kB] | epochs (best) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constant velocity | – | – | 0 | 1.83 | 13.65 | 34.83 | 86.37 | 256.10 | – | – | – | – |
| GRU baseline, 1 layer | 1 | 5 | 4542 | 0.98 ± 0.01 | 10.68 ± 0.17 | 31.72 ± 0.97 | 90.68 ± 4.39 | 316.95 ± 25.65 | 0.794 | not measured yet | 20.3 | 40 (39) |
| LSTM B (input 6), 1 layer | 1 | 5 | 6110 | 0.88 ± 0.01 | 10.24 ± 0.17 | 29.08 ± 1.48 | 75.76 ± 9.31 | 226.29 ± 61.11 | 0.254 | not measured yet | 26.5 | 40 (38) |
| GRU, 2 layers | 2 | 5 | 10878 | 0.86 ± 0.02 | 10.27 ± 0.10 | 30.27 ± 0.81 | 83.65 ± 5.06 | 279.78 ± 39.98 | 1.534 | not measured yet | 45.8 | 38 (35) |
| GRU, 3 layers | 3 | 5 | 17214 | 0.84 ± 0.01 | 10.40 ± 0.10 | 31.09 ± 0.51 | 87.62 ± 3.01 | 298.04 ± 21.18 | 2.257 | not measured yet | 71.6 | 35 (32) |
| LSTM B, 2 layers | 2 | 5 | 14558 | 0.83 ± 0.02 | 10.35 ± 0.38 | 30.95 ± 2.38 | 87.62 ± 12.65 | 299.91 ± 70.93 | 0.456 | not measured yet | 60.2 | 35 (31) |
| LSTM B, 3 layers | 3 | 5 | 23006 | 0.81 ± 0.01 | 10.29 ± 0.16 | 31.18 ± 1.28 | 89.97 ± 8.07 | 314.70 ± 56.53 | 0.597 | not measured yet | 94.2 | 40 (38) |

## Decision rule (first model − second model)

Difference of the means in cm; better / worse only when larger than the spread between seeds (larger of the two std). Negative = the deeper network has the smaller error.

| comparison | 0.1 s | 0.5 s | 1 s | 2 s | 5 s |
|---|---|---|---|---|---|
| GRU, 2 layers vs 1 layer | -0.123 (spread 0.017) **better** | -0.410 (spread 0.173) **better** | -1.444 (spread 0.974) **better** | -7.028 (spread 5.062) **better** | -37.170 (spread 39.980) no difference |
| GRU, 3 layers vs 1 layer | -0.144 (spread 0.015) **better** | -0.280 (spread 0.173) **better** | -0.621 (spread 0.974) no difference | -3.064 (spread 4.395) no difference | -18.910 (spread 25.648) no difference |
| LSTM B, 2 layers vs 1 layer | -0.050 (spread 0.021) **better** | +0.109 (spread 0.375) no difference | +1.863 (spread 2.385) no difference | +11.867 (spread 12.654) no difference | +73.629 (spread 70.926) worse |
| LSTM B, 3 layers vs 1 layer | -0.073 (spread 0.007) **better** | +0.050 (spread 0.168) no difference | +2.099 (spread 1.479) worse | +14.212 (spread 9.313) worse | +88.411 (spread 61.108) worse |
| GRU: 3 vs 2 layers | -0.021 (spread 0.017) **better** | +0.130 (spread 0.105) worse | +0.823 (spread 0.808) worse | +3.964 (spread 5.062) no difference | +18.259 (spread 39.980) no difference |
| LSTM B: 3 vs 2 layers | -0.023 (spread 0.021) **better** | -0.059 (spread 0.375) no difference | +0.236 (spread 2.385) no difference | +2.345 (spread 12.654) no difference | +14.783 (spread 70.926) no difference |

![error vs horizon](error_vs_horizon.png)

![relative to GRU](relative_to_gru.png)
