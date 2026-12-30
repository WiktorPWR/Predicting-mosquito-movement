# Depth study: does stacking recurrent layers help?

All networks so far had **one** recurrent layer. This study checks whether 2 or 3 stacked layers improve the
prediction. Only the number of layers changes; everything else stays as before:

- hidden 32 per layer, window 20 frames, 10 displacements at once;
- same data, normalisation and rollout;
- same training (Adam, lr 1e-3, batch 64, at least 20 epochs, early stopping, max 40), no dropout between layers;
- 5 seeds per variant.

| variant | cell | input | layers | compared with | parameters |
|---|---|---|---|---|---|
| GRU, 2 layers (`gru_l2`) | GRU | displacements (3) | 2 | GRU baseline, 1 layer (4 542) | 10 878 |
| GRU, 3 layers (`gru_l3`) | GRU | displacements (3) | 3 | GRU baseline, 1 layer | 17 214 |
| LSTM B, 2 layers (`lstm_b_l2`) | LSTM | displacements + accelerations (6) | 2 | LSTM B, 1 layer (6 110) | 14 558 |
| LSTM B, 3 layers (`lstm_b_l3`) | LSTM | displacements + accelerations (6) | 3 | LSTM B, 1 layer | 23 006 |

The 1-layer references are not retrained: their 5 seeds and evaluations come from the
[LSTM vs GRU study](../lstm/README.md) (`Results/lstm/`), on exactly the same test windows.

**Evaluation:** mean error at 0.1 / 0.5 / 1 / 2 / 5 s, mean ± std over the 5 seeds, plus call time and parameter
count.

**Decision rule** (as in the other studies): a deeper network counts as better or worse only when the difference
of the means is larger than the spread between seeds. Each deeper network is compared with its 1-layer reference,
and 3 layers with 2 layers.

## Code

The study reuses the LSTM study's network (`RNNNet` with `num_layers`) and its exact training function
(`Algorytms/lstm/train.py`, `main(variants=..., out_dir=...)`).

| file | purpose |
|---|---|
| [model.py](model.py) | the 4 variants and their 1-layer references |
| [train.py](train.py) | one run → `Results/depth/<variant>/seed<k>/` |
| [run_all.py](run_all.py) | all variants × seeds, N in parallel, slowest first (resumable) |
| [run.py](run.py) | evaluation, results table with the decision rule, figures → `Results/depth/` |
| [bench_cpu.py](bench_cpu.py) | call time of each variant (laptop / Raspberry Pi) |

## Usage

On the server (see [server/README.md](../../server/README.md)):

```
.venv/Scripts/python -m server.make_bundle depth          # on this computer → depth_server_bundle.zip
tmux new -s depth 'bash server/run_depth_study.sh 2>&1 | tee -a depth_study.log'   # on the server
```

Single steps:

```
python -m Algorytms.depth.run_all [--parallel 6]     # train (resumable)
python -m Algorytms.depth.run_all status             # progress
python -m Algorytms.depth.run [--jobs 6]             # evaluate, table, figures
```

## Results

Trained on the server (20 runs), evaluated on the benchmark. Full table with the decision rule:
[results.md](../../Results/depth/results.md); figures `error_vs_horizon.png`, `relative_to_gru.png` in
`Results/depth/`.

Mean error [cm], mean ± std over 5 seeds:

| model | layers | parameters | 0.1 s | 0.5 s | 1 s | 2 s | 5 s | call [ms] |
|---|---|---|---|---|---|---|---|---|
| GRU baseline | 1 | 4 542 | 0.98 ± 0.01 | 10.68 ± 0.17 | 31.7 ± 1.0 | 90.7 ± 4.4 | 317 ± 26 | 0.79 |
| GRU | 2 | 10 878 | 0.86 ± 0.02 | 10.27 ± 0.10 | 30.3 ± 0.8 | 83.7 ± 5.1 | 280 ± 40 | 1.53 |
| GRU | 3 | 17 214 | 0.84 ± 0.01 | 10.40 ± 0.10 | 31.1 ± 0.5 | 87.6 ± 3.0 | 298 ± 21 | 2.26 |
| LSTM B | 1 | 6 110 | 0.88 ± 0.01 | **10.24 ± 0.17** | **29.1 ± 1.5** | **75.8 ± 9.3** | **226 ± 61** | 0.25 |
| LSTM B | 2 | 14 558 | 0.83 ± 0.02 | 10.35 ± 0.38 | 31.0 ± 2.4 | 87.6 ± 12.7 | 300 ± 71 | 0.46 |
| LSTM B | 3 | 23 006 | **0.81 ± 0.01** | 10.29 ± 0.16 | 31.2 ± 1.3 | 90.0 ± 8.1 | 315 ± 57 | 0.60 |

Decision rule (deeper vs 1 layer; better / worse only when the difference is larger than the seed spread):

| comparison | 0.1 s | 0.5 s | 1 s | 2 s | 5 s |
|---|---|---|---|---|---|
| GRU 2 layers | **better** | **better** | **better** | **better** | no difference |
| GRU 3 layers | **better** | **better** | no difference | no difference | no difference |
| LSTM B 2 layers | **better** | no difference | no difference | no difference | worse |
| LSTM B 3 layers | **better** | no difference | worse | worse | worse |
| 3 vs 2 layers (GRU / LSTM B) | better (−0.02 cm) | worse / no diff. | worse / no diff. | no difference | no difference |

Training (validation loss at the best epoch, mean of 5 seeds; train − validation gap in brackets):
GRU 0.116 / 0.104 / 0.101 and LSTM B 0.106 / 0.099 / 0.096 for 1 / 2 / 3 layers; the gap grows from 0.0015 to
0.0049 for LSTM B.

**Conclusions:**

- **Depth helps only at short horizons.** At 0.1 s every deeper network beats its 1-layer reference by more than
  the seed spread: GRU −13 % (2 layers) and −15 % (3 layers), LSTM B −6 % and −8 %. LSTM B with 3 layers is the most
  accurate network of the project at 0.1 s (0.81 cm). The deeper networks fit the next 0.1 s better: their
  validation loss is lower.
- **The gain ends at ~0.4–0.5 s.** The deeper networks beat the 1-layer LSTM B only up to 0.36–0.46 s.
- **Beyond that, depth does not help the LSTM and 3 layers hurt it**: at 5 s 315 vs 226 cm. Same pattern as
  hidden 64 in the GRU experiments: a more flexible network fits the next frames better, but its own small errors
  build up faster when its forecast is fed back. The growing train − validation gap shows mild over-fitting.
- **GRU with 2 layers is the only deeper network better than its reference up to 2 s** (30.3 vs 31.7 cm at 1 s),
  but it is still behind the 1-layer LSTM B from 0.5 s on.
- **3 vs 2 layers:** only 0.02 cm at 0.1 s, otherwise no gain.
- **Cost:** call time grows almost linearly with the number of layers (GRU 0.79 → 1.53 → 2.26 ms, LSTM B 0.25 →
  0.46 → 0.60 ms); training takes 2–3× longer.
- **Decision:** depth does not pay off over all horizons; the 1-layer LSTM B stays the selected LSTM. If only
  horizons up to ~0.4 s mattered, a 2–3-layer LSTM B would be 6–8 % more accurate.
