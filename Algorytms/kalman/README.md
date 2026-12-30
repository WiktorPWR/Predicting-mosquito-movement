# Kalman filter (constant velocity)

**Final model: Kalman CV, setting 0.250 m/s**: a compromise over all horizons, chosen on the validation trajectories
(each horizon alone prefers a different setting, see test 3). Results: [Results/kalman/](../../Results/kalman/).

| file | purpose |
|---|---|
| `kalman_filter.py` | the filter (`KalmanCV`), chosen setting `SETTING_CM_S = 25.0` |
| `run.py` | evaluates the chosen setting → `Results/kalman/cv_0.250mps/` (~40 s) |
| `sweep.py` | first setting sweep → `Results/kalman/sweep/` (~7 min); `--fine`: fine sweep on validation → `Results/kalman/sweep_fine/` (~15 min); `--plot` redraws from the saved CSV |

## Model

State `[x, y, z, vx, vy, vz]`, constant velocity with white-noise acceleration, axes independent.
One tuning value, the **velocity setting s**:

- initial velocity std = s (the direction is unknown at the start);
- process noise q = s² / 1 s: the velocity may drift by ~s within one second;
- measurement noise from the training data (robust second differences): 0.0076 / 0.0072 / 0.0512 cm in x / y / z;
- interpolated frames are used as measurements with 1 cm noise (the measured gap-filling error), so the filter
  never runs blind through a gap.

The forecast is the constant-velocity extrapolation of the filtered state: p(t + h) = p(t) + v(t)·h.

The initial setting was half the maximum speed: v_max = 1.679 m/s (99.9th percentile of the measured speed in the
training data; the absolute maximum, 2.96 m/s, is most likely measurement error) → s = 0.84 m/s.

## Tests

### 1. Constant velocity vs constant acceleration (setting 0.84 m/s)

| horizon | CV mean | CA mean | CV max | CA max |
|---|---|---|---|---|
| 0.01 s | 0.16 cm | 0.28 cm | 1.3 cm | 2.3 cm |
| 0.1 s | 1.84 cm | 3.10 cm | 14 cm | 23 cm |
| 0.5 s | 13.6 cm | 47.1 cm | 80 cm | 3.1 m |
| 1 s | 34.6 cm | 1.76 m | 1.65 m | 11.5 m |
| 5 s | 2.5 m | 41.4 m | 10 m | 274 m |

The CA model estimates acceleration from noise and its parabola leaves the chamber; worse at every horizon.
**CA was dropped.**

### 2. First velocity setting sweep (on the test set)

10 settings evenly spaced over (0, v_max]: 0.168, 0.336, …, 1.679 m/s (0 itself makes the filter stop following
the measurements). Mean error [cm] on the benchmark:

| setting [m/s] | 0.01 s | 0.1 s | 0.5 s | 1 s | 2 s | 5 s |
|---|---|---|---|---|---|---|
| 0.168 | 0.19 | **1.71** | **12.7** | **32.8** | **82.0** | **244** |
| **0.336** | 0.17 | 1.76 | 13.1 | 33.6 | 83.5 | 248 |
| 0.840 | 0.16 | 1.84 | 13.6 | 34.6 | 85.3 | 252 |
| 1.007 | **0.15** | 1.86 | 13.7 | 34.8 | 85.7 | 252 |
| 1.679 | 0.16 | 1.92 | 14.1 | 35.4 | 86.7 | 254 |

Full table: [sweep_mean_error.md](../../Results/kalman/sweep/sweep_mean_error.md).

- Smaller settings smooth the velocity more and win from ~0.05 s on; larger ones win only 1–2 samples ahead.
- The setting matters little: the worst is only 4–7 % worse than the best at most horizons (max. 15 % at ~0.15 s).
- **0.336 m/s** has the lowest mean ratio to the best setting over 12 horizons (0.01–5 s), practically tied with
  0.168 m/s (which is 20 % worse one sample ahead). It was the first choice, but this sweep was scored on the
  benchmark (test) trajectories, so the setting was selected again, on validation data only (test 3).

### 3. Fine velocity setting sweep (on the validation set)

23 settings from 0.005 to 1.679 m/s, dense near zero and between the values above. **Selection on the 355 validation
trajectories** (never used for testing), same criterion: lowest mean ratio to the best setting over 12 horizons.
The test columns are only reported. Mean error [cm]:

| setting [m/s] | val 0.1 s | val 0.5 s | val 1 s | val 5 s | val error / best | test 0.1 s | test 1 s | test 5 s |
|---|---|---|---|---|---|---|---|---|
| 0.005 | 2.35 | 14.20 | 35.55 | **264.2** | 1.663 | 2.11 | 31.98 | 233.5 |
| 0.020 | 1.90 | **13.44** | **34.85** | 266.4 | 1.226 | 1.71 | 31.30 | 235.3 |
| 0.050 | **1.86** | 13.58 | 35.33 | 270.0 | 1.117 | 1.67 | 31.71 | 238.4 |
| 0.100 | 1.87 | 13.84 | 35.96 | 273.7 | 1.071 | 1.68 | 32.27 | 241.5 |
| 0.200 | 1.91 | 14.24 | 36.79 | 277.9 | 1.053 | 1.72 | 33.02 | 245.1 |
| **0.250** | 1.93 | 14.38 | 37.07 | 279.1 | **1.0528** | 1.74 | 33.27 | 246.2 |
| 0.336 | 1.96 | 14.57 | 37.44 | 280.7 | 1.0549 | 1.76 | 33.60 | 247.6 |
| 1.679 | 2.14 | 15.59 | 39.32 | 287.9 | 1.099 | 1.92 | 35.35 | 254.4 |

Full table (all 23 settings): [fine.md](../../Results/kalman/sweep_fine/fine.md); figures `fine_mean_error.png`, `fine_relative_error.png`, `fine_sweep.png`.

- **No setting is best at every horizon.** Each horizon has its own optimum: ~1 m/s at 0.01 s (the filter must
  react fast), 0.04–0.06 m/s at 0.1 s, 0.02 m/s at 0.5–1 s, 0.005–0.01 m/s at 2–5 s (a stiffer filter
  extrapolates a smoother velocity). The per-horizon optima are the same on validation and test.
- **0.250 m/s is a compromise between these optima → final setting**, not the best setting for any single horizon.
  It never stands out badly: on average it is 5.3 % behind the best setting of each horizon (the lowest such value
  of all 23). Settings of 0.02–0.05 m/s are better from 0.1 s on (31.3 vs 33.3 cm at 1 s on the test set) but
  2–3× worse at 0.01 s (0.39 vs 0.17 cm).
- The criterion is flat around the choice: 0.2–0.34 m/s are at most 0.2 % behind; on the test set 0.336 m/s
  differs by 0.02 cm at 0.1 s and 0.3 cm at 1 s.
- Near zero (0.005–0.01 m/s) the short-horizon error rises sharply: the whole minimum is covered.

## Results (setting 0.250 m/s, 20 benchmark trajectories, ~72 000 predictions per horizon)

| horizon | mean | median | p95 | max | within 1 cm | within 5 cm | within 10 cm |
|---|---|---|---|---|---|---|---|
| 0.01 s | 0.17 cm | 0.13 cm | 0.48 cm | 1.43 cm | 99.9 % | 100 % | 100 % |
| 0.05 s | 0.84 cm | 0.68 cm | 2.04 cm | 6.4 cm | 69.0 % | 100 % | 100 % |
| 0.1 s | 1.74 cm | 1.49 cm | 3.92 cm | 13.2 cm | 30.0 % | 98.4 % | 100 % |
| 0.2 s | 3.92 cm | 3.37 cm | 8.74 cm | 29.1 cm | 6.3 % | 72.7 % | 97.4 % |
| 0.5 s | 12.9 cm | 10.9 cm | 30.2 cm | 71 cm | 0.4 % | 15.5 % | 45.0 % |
| 1 s | 33.3 cm | 28.3 cm | 77.6 cm | 1.54 m | 0 % | 2.2 % | 10.1 % |
| 2 s | 82.9 cm | 72.9 cm | 1.83 m | 3.17 m | 0 % | 0.2 % | 1.4 % |
| 5 s | 2.46 m | 2.34 m | 4.95 m | 9.14 m | 0 % | 0 % | 0.1 % |

Full table with every metric and per-trajectory means: [summary.md](../../Results/kalman/cv_0.250mps/summary.md).

## Conclusions

- Up to ~0.1 s the constant-velocity Kalman filter is accurate (< 2 cm mean, 98 % within 5 cm).
- Beyond ~0.5 s no constant-velocity model can follow: the mosquito turns more than once per second, and no setting
  brings the 1 s error below ~33 cm.
- One sample ahead, plain 2-point extrapolation (0.12 cm) is slightly better than the filter (0.17 cm): the data
  are already smoothed by the tracker, so the filter's extra smoothing costs a little at the shortest horizon.
- Convergence after a cold start ([Results/particle/convergence/](../../Results/particle/convergence/)): the
  filter is **sensible from the 2nd sample** (0.02 s) at every horizon: after one sample it knows no velocity
  (0.1 s error 4.9 cm), after two it is already at its steady state (1.7 cm).
