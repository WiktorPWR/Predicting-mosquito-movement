# Learned Kalman filters

Extension of the Kalman filter study ([../kalman/](../kalman/README.md)): the noise parameters are learned from
the data with four methods, and three richer motion models are added.

**Learning methods** (the letter in every model name):

| letter | method | what it optimises |
|---|---|---|
| A | gradient through the filter (PyTorch, Adam, log-parameters) | mean error of the 0.1 s prediction on training windows; early stopping on validation |
| B | grid search on the validation trajectories | mean error of the 0.1 s prediction on validation |
| C | EM (Kalman filter + RTS smoother, Shumway & Stoffer) | likelihood of the measurements on the training set (no prediction error) |
| D | Optuna (TPE, Bayesian optimisation) | mean error of the 0.1 s prediction on validation |

**Models:**

| # | model | parameters | methods |
|---|---|---|---|
| 1 | CV Kalman (white-noise acceleration) | q and r per axis | A, B (q, r scale), C |
| 2 | CA Kalman (white-noise jerk) | q and r per axis | C |
| 3 | CV Kalman with adaptive Q | base Q multiplier, NIS threshold, boost factor | D (r and the Q shape from C) |
| 4 | IMM straight / turn, two CV filters | q, r per mode; Pi from the label sequence | C, B |
| 5 | Zuo et al. (2026) free-flight model | alpha(s) and Delta per flight mode | sparse Bayesian regression + EM; EKF, IMM, Monte Carlo |

Shared rules: interpolated frames are measurements with variance 1 cm² (as in the original Kalman filter, which
the new code reproduces exactly with q = 625, r from the data); the filter starts at the first frame with velocity
0 ± 0.5 m/s; scoring is the common benchmark (20 test trajectories, horizons 10 ms – 5 s).

**Straight / turn segmentation (IMM):** a frame is straight when the direction of motion over the previous and
the next 0.05 s differs by less than 10° (also 5° and 20°), the speed is at least 5 cm/s, and this lasts at least
0.2 s. Labels use future frames, so they exist only for learning.

**Zuo model:** dv/dt = alpha(|v|) v + noise. Samples from central differences over ±0.05 s; basis
phi_m(s) = L_m(s/0.5) exp(-s/1), m = 0..5 (substitute for the paper's basis, whose exact form is in its
Supplementary Materials); EM for the prior and noise variances, sequential thresholding, BIC; flight modes by
k-means on the two most important per-trajectory coefficients (robust scaling).

## Files

| file | content |
|---|---|
| [core.py](core.py) | batched per-axis CV / CA filter, RTS smoother, EM, 0.1 s objective, benchmark wrapper |
| [torch_kf.py](torch_kf.py) | method A |
| [imm.py](imm.py) | segmentation, transition matrix, two-mode IMM |
| [zuo.py](zuo.py) | Zuo model: basis, sparse Bayesian EM, modes, EKF / IMM / Monte Carlo predictors |
| [run.py](run.py) | every learning step (cached), evaluation, `Results/kalman_learned/summary.md` |
| [plots.py](plots.py) | figures in `Results/kalman_learned/` |

## Usage (from the repository root)

```
.venv/Scripts/python -m Algorytms.kalman_learned.run [--jobs 4]   # learn (cached per step) and evaluate
.venv/Scripts/python -m Algorytms.kalman_learned.plots            # figures
```

Learned parameters: `Results/kalman_learned/learned/<step>.json`; logs: `Results/kalman_learned/logs/`;
test results per model: `Results/kalman_learned/<model>/`.
