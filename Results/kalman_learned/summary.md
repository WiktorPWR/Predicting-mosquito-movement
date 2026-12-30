# Learned Kalman filters

Mean position error [cm]. `val 0.1 s`: validation trajectories (the quantity minimised by A, B, D); test: the 20 benchmark trajectories. Methods: A gradient, B grid, C EM, D Optuna.

| model | method | val 0.1 s | test 0.1 s | 0.5 s | 1 s | 2 s | 5 s |
|---|---|---|---|---|---|---|---|
| Kalman CV 0.250 m/s (previous, sweep) | sweep | 1.936 | 1.74 | 12.91 | 33.27 | 82.88 | 246.16 |
| Kalman CV, EM | C | 2.050 | 1.84 | 13.63 | 34.61 | 85.36 | 251.71 |
| Kalman CV, grid | B | 1.858 | 1.67 | 12.19 | 31.73 | 79.71 | 238.56 |
| Kalman CV, gradient | A | 1.845 | 1.66 | 12.12 | 31.51 | 78.98 | 236.48 |
| Kalman CA, EM | C | 5.002 | 4.49 | 87.08 | 335.48 | 1319.60 | 8176.03 |
| Kalman CV, adaptive Q, Optuna | D | 1.853 | 1.67 | 12.12 | 31.55 | 79.19 | 237.15 |
| IMM straight/turn, EM (5 deg) | C | 2.057 | 1.85 | 13.67 | 34.69 | 85.50 | 252.01 |
| IMM straight/turn, EM (10 deg) | C | 2.052 | 1.85 | 13.64 | 34.64 | 85.41 | 251.82 |
| IMM straight/turn, grid (10 deg) | B | 1.875 | 1.69 | 12.44 | 32.29 | 80.88 | 241.36 |
| IMM straight/turn, EM (20 deg) | C | 2.050 | 1.84 | 13.63 | 34.61 | 85.36 | 251.70 |
| Zuo EKF (active mode) | Zuo | 1.866 | 1.69 | 12.40 | 32.63 | 84.60 | 263.14 |
| Zuo IMM (CV idle + EKF active) | Zuo | 1.868 | 1.69 | 12.18 | 31.36 | 78.99 | 239.19 |
| Zuo model, Monte Carlo (no filter) | Zuo | 1.850 | 1.67 | 11.95 | 29.27 | 64.63 | 136.52 |
