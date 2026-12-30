"""Sweep the Kalman CV velocity setting.

N_SETTINGS values evenly spaced over (0, v_max]: v_max * k / N for k = N..1.
Zero itself is left out: with no process noise and no velocity uncertainty the
gain decays to zero and the filter stops following the measurements.

Writes only the comparison to Results/kalman/sweep/ (no figures: the figures come from the fine sweep):
    sweep_mean_error.md                table: mean error per setting at key horizons (+ best marked)
    sweep_mean_error_by_horizon.csv    mean error for all 500 horizons x settings

This first sweep picked 0.336 m/s, but it was scored on the test set; it is kept for reference. The final setting
comes from the fine sweep below and is fixed in kalman_filter.SETTING_CM_S; evaluate it with
    .venv/Scripts/python -m Algorytms.kalman.run

Fine sweep (--fine): 23 settings from 0.005 to 1.679 m/s, dense near zero and between the 10 values above,
selected on the VALIDATION trajectories (355, never used for testing; the test set is only reported):
    Results/kalman/sweep_fine/: fine_val_by_horizon.csv, fine_test_by_horizon.csv, fine.md, fine_sweep.png,
    fine_mean_error.png, fine_relative_error.png (validation, the PLOT_SETTINGS_MPS subset, one marker each)

Usage (from the repo root):
    .venv/Scripts/python -m Algorytms.kalman.sweep            # run the sweep (~7 min)
    .venv/Scripts/python -m Algorytms.kalman.sweep --plot     # rewrite the table from the saved CSV
    .venv/Scripts/python -m Algorytms.kalman.sweep --fine [--plot]   # fine sweep, validation + test (~15 min)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from Algorytms.common import data
from Algorytms.common.data import FRAME_S, RESULTS_DIR
from Algorytms.common.evaluation import TABLE_STEPS, score
from Algorytms.common.ml_data import ML_DIR
from Algorytms.common.plots import (INK, INK2, SERIES, SURFACE, _fig, _style, plot_sweep, plt, points,
                                    REPORT_STEPS)
from Algorytms.kalman.kalman_filter import KalmanCV

N_SETTINGS = 10
SWEEP_DIR = RESULTS_DIR / "kalman" / "sweep"
CSV = SWEEP_DIR / "sweep_mean_error_by_horizon.csv"
FINE_DIR = RESULTS_DIR / "kalman" / "sweep_fine"
FINE_SETTINGS_MPS = [0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.14, 0.168, 0.20, 0.25, 0.30,
                     0.336, 0.40, 0.504, 0.672, 0.84, 1.007, 1.343, 1.679]
# settings shown in fine_mean_error.png / fine_relative_error.png (23 markers per horizon would not be readable);
# they include the best setting of every reported horizon on validation
PLOT_SETTINGS_MPS = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.25, 0.336, 0.504, 1.007, 1.679]
FIRST_CHOICE_MPS = 0.336   # choice of the first sweep (scored on the test set), named in fine.md
_W = {}    # per worker process: measurement noise, validation and test trajectories


def _init(meas_std):
    _W["meas"] = meas_std
    _W["val"] = [data.load_trajectory(t) for t in json.loads((ML_DIR / "splits.json").read_text())["val"]]
    _W["test"] = data.test_set()


def _score_setting(s_mps):
    """Mean error per horizon (and number of scored predictions) on validation and test for one setting."""
    f = KalmanCV(_W["meas"], setting=s_mps * 100)
    sv, st = score(f, _W["val"])[0], score(f, _W["test"])[0]
    return s_mps, sv["mean_cm"].to_numpy(), sv["n"].to_numpy(), st["mean_cm"].to_numpy()


def fine_sweep(run=True):
    FINE_DIR.mkdir(parents=True, exist_ok=True)
    fv, ft = FINE_DIR / "fine_val_by_horizon.csv", FINE_DIR / "fine_test_by_horizon.csv"
    if run:
        meas = data.measurement_noise(data.train_set())
        h = np.arange(1, 501) * FRAME_S
        val, test, n_val = pd.DataFrame({"horizon_s": h}), pd.DataFrame({"horizon_s": h}), None
        with ProcessPoolExecutor(4, initializer=_init, initargs=(meas,)) as pool:
            for s, mv, nv, mt in pool.map(_score_setting, FINE_SETTINGS_MPS):
                val[f"{s:.3f}"], test[f"{s:.3f}"], n_val = mv, mt, nv
                print(f"  setting {s:.3f} m/s: val 0.1 s {mv[9]:.3f}  1 s {mv[99]:.2f}  5 s {mv[499]:.1f} cm", flush=True)
        val.insert(1, "n_val", n_val)
        val.to_csv(fv, index=False); test.to_csv(ft, index=False)
    val, test = pd.read_csv(fv), pd.read_csv(ft)
    cols = [c for c in test.columns if c != "horizon_s"]
    rows = np.array(TABLE_STEPS) - 1
    rel = (val[cols].iloc[rows] / val[cols].iloc[rows].min(axis=1).to_numpy()[:, None]).mean()   # mean ratio to best
    best = rel.idxmin()
    rep = np.array(REPORT_STEPS) - 1
    hdr = [f"{s * FRAME_S:g} s" for s in REPORT_STEPS]
    lines = ["# Kalman CV: fine velocity-setting sweep\n",
             f"{len(cols)} settings. **Selection on the validation trajectories** (355, never used for testing): "
             "lowest mean ratio of the mean error to the best setting over 12 horizons (0.01 ... 5 s). The test "
             "columns are only reported. Scored validation predictions per horizon: "
             + ", ".join(f"{hd} {int(val['n_val'].iloc[r])}" for hd, r in zip(hdr, rep)) + ".\n",
             f"**Selected on validation: {best} m/s**, a compromise over all horizons: each horizon alone prefers a "
             f"different setting. (First sweep, on the test set: {FIRST_CHOICE_MPS:.3f} m/s.)\n",
             "| setting [m/s] | " + " | ".join(f"val {hd}" for hd in hdr) + " | val error / best | "
             + " | ".join(f"test {hd}" for hd in hdr) + " |", "|" + "---|" * (2 * len(hdr) + 2)]
    for c in cols:
        mark = lambda x: f"**{x}**" if c in (best, f"{FIRST_CHOICE_MPS:.3f}") else x
        lines.append(f"| {mark(c)} | " + " | ".join(f"{val[c].iloc[r]:.2f}" for r in rep) + f" | {rel[c]:.4f} | "
                     + " | ".join(f"{test[c].iloc[r]:.2f}" for r in rep) + " |")
    (FINE_DIR / "fine.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_fine(val, test, cols, best)
    shown = [f"{s:.3f}" for s in PLOT_SETTINGS_MPS]
    plot_sweep(val[["horizon_s"] + shown], FINE_DIR, chosen=best,
               title="Kalman CV: velocity setting sweep, validation trajectories", prefix="fine")
    print("\n".join(lines[2:]))


def plot_fine(val, test, cols, best):
    """One panel per reported horizon: mean error vs setting (log x), validation and test as separate points."""
    s = np.array([float(c) for c in cols])
    fig, axes = _fig(1, len(REPORT_STEPS), figsize=(4.0 * len(REPORT_STEPS), 4.2))
    for ax, step in zip(axes, REPORT_STEPS):
        r = step - 1
        points(ax, s, val[cols].iloc[r], SERIES[0], "o", "validation (selection)", ms=5)
        points(ax, s, test[cols].iloc[r], SERIES[1], "s", "test (reported)", ms=5, hollow=True)
        ax.axvline(float(best), color=INK2, lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xticks([0.01, 0.03, 0.1, 0.3, 1], ["0.01", "0.03", "0.1", "0.3", "1"])
        ax.minorticks_off()
        ax.set_title(f"horizon {step * FRAME_S:g} s", color=INK, loc="left", fontsize=11)
        ax.set_xlabel("velocity setting [m/s] (log)", color=INK2)
        _style(ax)
    axes[0].set_ylabel("mean position error [cm]", color=INK2)
    axes[-1].legend(frameon=False, labelcolor=INK, fontsize=9, loc="lower right")
    fig.suptitle(f"Kalman CV: velocity setting sweep (dashed: selected compromise over all horizons, {best} m/s)", color=INK, x=0.01,
                 ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(FINE_DIR / "fine_sweep.png", dpi=120, facecolor=SURFACE); plt.close(fig)


def write_table(df):
    """Markdown table of mean error at TABLE_STEPS, one row per setting; best per horizon in bold."""
    t = df.set_index("horizon_s").iloc[np.array(TABLE_STEPS) - 1].T
    t.columns = [f"{h:g}s" for h in t.columns]
    rel = (t / t.min()).mean(axis=1)
    lines = ["| setting [m/s] | " + " | ".join(t.columns) + " | mean error / best |", "|" + "---|" * (len(t.columns) + 2)]
    for s, r in t.iterrows():
        cells = [f"**{v:.2f}**" if v == t[c].min() else f"{v:.2f}" for c, v in r.items()]
        lines.append(f"| {s} | " + " | ".join(cells) + f" | {rel[s]:.4f} |")
    (SWEEP_DIR / "sweep_mean_error.md").write_text(
        "# Kalman CV: velocity setting sweep\n\nMean position error [cm] per prediction horizon on the test set; "
        "bold = best setting for that horizon. Last column: mean ratio to the best setting over these horizons "
        "(lower is better).\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    return t, rel


def main():
    if "--fine" in sys.argv:
        return fine_sweep(run="--plot" not in sys.argv)
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    if "--plot" not in sys.argv:
        train = data.train_set()
        v_max = data.max_speed(train)
        meas_std = data.measurement_noise(train)
        settings = v_max * np.arange(1, N_SETTINGS + 1) / N_SETTINGS
        print(f"v_max = {v_max / 100:.3f} m/s, settings [m/s]: {np.round(settings / 100, 3)}")
        test = data.test_set()
        df = pd.DataFrame({"horizon_s": np.arange(1, 501) * FRAME_S})
        for s in settings:
            df[f"{s / 100:.3f}"] = score(KalmanCV(meas_std, setting=s), test)[0]["mean_cm"].to_numpy()
            print(f"  setting {s / 100:.3f} m/s done")
        df.to_csv(CSV, index=False)
    df = pd.read_csv(CSV, dtype={"horizon_s": float})
    df.columns = ["horizon_s"] + [f"{float(c):.3f}" for c in df.columns[1:]]
    t, rel = write_table(df)
    print(t.round(2).to_string())
    print(f"lowest mean error / best: {rel.idxmin()} m/s")


if __name__ == "__main__":
    main()
