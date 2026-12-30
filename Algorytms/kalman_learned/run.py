"""Learned Kalman filters: every learning method, then the evaluation on the test trajectories.

Letters = learning method:  A gradient through the filter (PyTorch),  B grid search on validation,
C EM (maximum likelihood of the measurements),  D Optuna (Bayesian optimisation, TPE).
A, B and D minimise the mean error of the 0.1 s prediction on the validation trajectories; C does not look at
predictions at all. Every model is then scored on the 20 test trajectories at all horizons (common/evaluation.py).

  1. CV Kalman, q and r per axis:          A, B (q and a scale of r), C
  2. CA Kalman (constant acceleration):    C
  3. CV Kalman with adaptive Q:            D (base Q = c * q_C, NIS threshold, boost factor; r from C)
  4. IMM straight / turn (two CV filters): C (EM on the straight and on the turn segments), B (q per mode on
                                           validation origins of that mode); thresholds 5 / 10 / 20 deg for C
  5. Zuo et al. 2026 free-flight model:    sparse Bayesian regression + EM; EKF (active mode), IMM CV + EKF,
                                           Monte Carlo of the model alone

Steps are cached in Results/kalman_learned/learned/<step>.json (delete a file to redo that step).

Usage (from the repo root):
    .venv/Scripts/python -m Algorytms.kalman_learned.run [--jobs 4]          # learn everything, then evaluate
    .venv/Scripts/python -m Algorytms.kalman_learned.run --learn-only
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from Algorytms.common import data
from Algorytms.common.data import RESULTS_DIR
from Algorytms.common.ml_data import ML_DIR

OUT = RESULTS_DIR / "kalman_learned"
LEARNED = OUT / "learned"
LOGS = OUT / "logs"
THRESHOLDS = (5.0, 10.0, 20.0)
MAIN_THRESHOLD = 10.0
Q_GRID = np.logspace(0, 5, 21)                 # cm^2/s^3: speed settings ~0.01 .. 3 m/s
R_SCALES = (0.25, 1.0, 4.0, 16.0, 64.0, 256.0, 1024.0)   # x the per-axis noise variance from the data
N_TRIALS = 120
Q_DEFAULT = 625.0                              # the current Kalman CV (0.250 m/s): q = s^2 / 1 s
REPORT = (10, 50, 100, 200, 500)


def _logger(name):
    LOGS.mkdir(parents=True, exist_ok=True)
    f = open(LOGS / f"{name}.log", "a", encoding="utf-8")

    def log(msg):
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")
        f.flush()
    return log


def _save(name, obj):
    LEARNED.mkdir(parents=True, exist_ok=True)
    (LEARNED / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def load(name):
    p = LEARNED / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def r_data():
    return data.measurement_noise(data.train_set()) ** 2


# ----------------------------------------------------------------------------------------------------- jobs
def job_em(name, model, segment=None):
    """EM on the whole training set (segment None) or on the straight / turn segments for one angle threshold."""
    from Algorytms.kalman_learned import core, imm
    log = _logger(name)
    seqs = core.split_seqs("train")
    if segment is not None:
        angle, mode = segment
        labels = [imm.straight_labels(p, angle) for p, _ in seqs]
        seqs = imm.segments(seqs, labels, mode == "straight")
        log(f"{mode} segments, {angle:g} deg: {len(seqs)} pieces, {sum(len(p) for p, _ in seqs)} frames")
    q0 = np.full(3, Q_DEFAULT if model == "cv" else 1e7)
    t0 = time.time()
    q, r, hist = core.em(core.make_batches(seqs), model, q0, r_data(), max_iter=80, tol=1e-7, log=log)
    _save(name, dict(method="C", model=model, q=q.tolist(), r=r.tolist(), history=hist, seconds=time.time() - t0,
                     segment=None if segment is None else dict(angle_deg=segment[0], mode=segment[1])))
    return name


def job_grid():
    from Algorytms.kalman_learned import core
    log = _logger("cv_grid")
    val = core.make_batches(core.split_seqs("val"))
    r0 = r_data()
    rows = []
    for rs in R_SCALES:
        for q in Q_GRID:
            e = core.objective(val, "cv", q, rs * r0)
            rows.append(dict(q=float(q), r_scale=rs, val_cm=e))
            log(f"q {q:10.2f}  r x{rs:5.2f}: val 0.1 s {e:.4f} cm")
    best = min(rows, key=lambda d: d["val_cm"])
    _save("cv_grid", dict(method="B", model="cv", q=[best["q"]] * 3, r=(best["r_scale"] * r0).tolist(),
                          best=best, grid=rows))
    return "cv_grid"


def job_grad():
    import torch
    torch.set_num_threads(1)
    from Algorytms.kalman_learned import core, torch_kf
    log = _logger("cv_grad")
    val = core.make_batches(core.split_seqs("val"))
    t0 = time.time()
    q, r, hist = torch_kf.train(core.split_seqs("train"), val, np.full(3, Q_DEFAULT), r_data(), log=log)
    _save("cv_grad", dict(method="A", model="cv", q=q.tolist(), r=r.tolist(), history=hist, seconds=time.time() - t0))
    return "cv_grad"


def job_zuo():
    from Algorytms.kalman_learned import core, zuo
    log = _logger("zuo")
    res = zuo.learn(core.split_seqs("train"), log=log)
    _save("zuo", res)
    return "zuo"


def job_optuna():
    import optuna
    from Algorytms.kalman_learned import core
    log = _logger("cv_adaptive")
    em = load("cv_em")
    q_em, r_em = np.array(em["q"]), np.array(em["r"])
    val = core.make_batches(core.split_seqs("val"))
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def f(trial):
        c = trial.suggest_float("c", 1e-5, 1e2, log=True)
        thr = trial.suggest_float("threshold", 1.0, 200.0, log=True)
        beta = trial.suggest_float("boost", 1.0, 1e4, log=True)
        e = core.objective(val, "cv", c * q_em, r_em, adapt=(thr, beta))
        log(f"trial {trial.number:3d}: c {c:.4f}  threshold {thr:.2f}  boost {beta:.1f}  val {e:.4f} cm")
        return e

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    study.enqueue_trial(dict(c=1.0, threshold=200.0, boost=1.0))      # = the EM filter without adaptation
    study.optimize(f, n_trials=N_TRIALS)
    b = study.best_params
    _save("cv_adaptive", dict(method="D", model="cv", q=(b["c"] * q_em).tolist(), r=r_em.tolist(),
                              adapt=[b["threshold"], b["boost"]], best=dict(b, val_cm=study.best_value),
                              trials=[dict(t.params, val_cm=t.value) for t in study.trials]))
    return "cv_adaptive"


def job_imm_grid(angle=MAIN_THRESHOLD):
    from Algorytms.kalman_learned import core, imm
    name = f"imm_grid_{angle:g}"
    log = _logger(name)
    seqs = core.split_seqs("val")
    labels = [imm.straight_labels(p, angle) for p, _ in seqs]
    val = core.make_batches(seqs, extra=dict(straight=labels, turn=[~l for l in labels]))
    r_em = np.array(load("cv_em")["r"])
    out = {}
    for mode in ("straight", "turn"):
        rows = []
        for q in Q_GRID:
            e = core.objective(val, "cv", q, r_em, mask_key=mode)
            rows.append(dict(q=float(q), val_cm=e))
            log(f"{mode}: q {q:10.2f}  val 0.1 s ({mode} origins) {e:.4f} cm")
        out[mode] = dict(best=min(rows, key=lambda d: d["val_cm"]), grid=rows)
    _save(name, dict(method="B", angle_deg=angle, q_straight=[out["straight"]["best"]["q"]] * 3,
                     q_turn=[out["turn"]["best"]["q"]] * 3, r=r_em.tolist(), grid=out))
    return name


def run_jobs(jobs, n):
    todo = [(name, fn, args) for name, fn, args in jobs if load(name) is None]
    if not todo:
        return
    print(f"  {len(todo)} step(s): {', '.join(t[0] for t in todo)}  (logs: {LOGS})", flush=True)
    with ProcessPoolExecutor(n) as pool:
        futs = {pool.submit(fn, *args): name for name, fn, args in todo}
        for f in as_completed(futs):
            print(f"  done: {f.result()}", flush=True)


def learn(n_jobs):
    stage1 = [("cv_em", job_em, ("cv_em", "cv")), ("ca_em", job_em, ("ca_em", "ca")),
              ("cv_grid", job_grid, ()), ("cv_grad", job_grad, ()), ("zuo", job_zuo, ())]
    stage1 += [(f"imm_em_{a:g}_{m}", job_em, (f"imm_em_{a:g}_{m}", "cv", (a, m)))
               for a in THRESHOLDS for m in ("straight", "turn")]
    run_jobs(stage1, n_jobs)
    run_jobs([("cv_adaptive", job_optuna, ()), (f"imm_grid_{MAIN_THRESHOLD:g}", job_imm_grid, ())], n_jobs)


# --------------------------------------------------------------------------------------------- final models
def models():
    """All learned models as benchmark predictors: [(model, method letter, short description)]."""
    from Algorytms.kalman_learned import core, imm, zuo
    out = []
    for name, label, method in (("cv_em", "Kalman CV, EM", "C"), ("cv_grid", "Kalman CV, grid", "B"),
                                ("cv_grad", "Kalman CV, gradient", "A"), ("ca_em", "Kalman CA, EM", "C")):
        p = load(name)
        out.append((core.LinearKF(p["model"], p["q"], p["r"], f"kalman_learned/{name}", label,
                                  extra_params=dict(method=method)), method))
    p = load("cv_adaptive")
    out.append((core.LinearKF("cv", p["q"], p["r"], "kalman_learned/cv_adaptive", "Kalman CV, adaptive Q, Optuna",
                              adapt=tuple(p["adapt"]), extra_params=dict(method="D")), "D"))
    seqs = core.split_seqs("train")
    for a in THRESHOLDS:
        Pi = imm.transition_matrix([imm.straight_labels(pp, a) for pp, _ in seqs])
        s, t = load(f"imm_em_{a:g}_straight"), load(f"imm_em_{a:g}_turn")
        out.append((imm.IMM([s["q"], t["q"]], [s["r"], t["r"]], Pi, f"kalman_learned/imm_em_{a:g}",
                             f"IMM straight/turn, EM ({a:g} deg)", dict(method="C", angle_deg=a)), "C"))
        if a == MAIN_THRESHOLD:
            g = load(f"imm_grid_{a:g}")
            out.append((imm.IMM([g["q_straight"], g["q_turn"]], [g["r"], g["r"]], Pi, f"kalman_learned/imm_grid_{a:g}",
                                 f"IMM straight/turn, grid ({a:g} deg)", dict(method="B", angle_deg=a)), "B"))
    z, r_em = load("zuo"), load("cv_em")["r"]
    act = (zuo.Alpha(z["active"]["w"], z["active"]["basis"]), z["active"]["delta"])
    idle = (None, z["idle"]["delta"])
    out.append((zuo.ZuoFilter([act], r_em, "kalman_learned/zuo_ekf", "Zuo EKF (active mode)"), "Zuo"))
    out.append((zuo.ZuoFilter([idle, act], r_em, "kalman_learned/zuo_imm", "Zuo IMM (CV idle + EKF active)",
                              Pi=[[zuo.STICKY, 1 - zuo.STICKY], [1 - zuo.STICKY, zuo.STICKY]]), "Zuo"))
    out.append((zuo.ZuoMC(zuo.Alpha(z["all"]["w"], z["all"]["basis"]), z["all"]["delta"], "kalman_learned/zuo_mc",
                          "Zuo model, Monte Carlo (no filter)"), "Zuo"))
    return out


def val_error(model, h=10):
    """Mean error of the h-step prediction on the validation trajectories (same origins as the benchmark)."""
    from Algorytms.common.evaluation import MIN_HISTORY
    ids = json.loads((ML_DIR / "splits.json").read_text())["val"]
    s, k = 0.0, 0
    for tid in ids:
        tr = data.load_trajectory(tid)
        n = len(tr.pos)
        o = np.arange(MIN_HISTORY - 1, n - h)
        o = o[tr.measured[o] & tr.measured[o + h]]
        if len(o) == 0:
            continue
        pred = model.forecast(tr.pos, tr.measured, o, h)[:, -1]
        e = np.linalg.norm(pred - tr.pos[o + h], axis=1)
        s += e.sum()
        k += len(e)
    return s / k


def job_eval(i):
    from Algorytms.common.evaluation import evaluate
    model, method = models()[i]
    v = val_error(model)
    st = evaluate(model, data.test_set(), extra_params=dict(val_mean_cm_0_1s=v), out=RESULTS_DIR / model.name)
    return i, model.name, model.label, method, v, st[st["step"].isin(REPORT)]["mean_cm"].tolist()


def evaluate_all(n_jobs):
    rows = [None] * len(models())
    with ProcessPoolExecutor(n_jobs) as pool:
        for f in as_completed([pool.submit(job_eval, i) for i in range(len(rows))]):
            i, name, label, method, v, test = f.result()
            rows[i] = (name, label, method, v, test)
            print(f"  {label:42s} [{method}] val 0.1 s {v:.3f}  test " + "  ".join(f"{x:.2f}" for x in test), flush=True)
    write_summary(rows)


def write_summary(rows):
    import pandas as pd
    ref = pd.read_csv(RESULTS_DIR / "kalman" / "cv_0.250mps" / "horizon_stats.csv")
    ref_test = ref[ref["step"].isin(REPORT)]["mean_cm"].tolist()
    lines = ["# Learned Kalman filters\n",
             "Mean position error [cm]. `val 0.1 s`: validation trajectories (the quantity minimised by A, B, D); "
             "test: the 20 benchmark trajectories. Methods: A gradient, B grid, C EM, D Optuna.\n",
             "| model | method | val 0.1 s | test 0.1 s | 0.5 s | 1 s | 2 s | 5 s |", "|---|---|---|---|---|---|---|---|",
             "| Kalman CV 0.250 m/s (previous, sweep) | sweep | 1.936 | " + " | ".join(f"{x:.2f}" for x in ref_test) + " |"]
    for name, label, method, v, test in rows:
        lines.append(f"| {label} | {method} | {v:.3f} | " + " | ".join(f"{x:.2f}" for x in test) + " |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved {OUT / 'summary.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--learn-only", action="store_true")
    args = ap.parse_args()
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    learn(args.jobs)
    if not args.learn_only:
        evaluate_all(args.jobs)


if __name__ == "__main__":
    main()
