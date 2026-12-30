"""Redraw every result figure from the saved results (no training, no re-evaluation), then refresh Figures/.

Uses the saved horizon_stats.csv, history.json, sweep / convergence CSVs and eval.json files:
  - error_vs_horizon.png of every evaluated model;
  - training_curve.png of every GRU and of the selected LSTM / transformer;
  - Kalman setting sweeps (table of the first one, figures of the fine one), particle-filter sweeps and convergence;
  - model comparison, GRU experiments, LSTM, transformer and depth studies, final benchmark;
  - finally Figures/ (Algorytms/collect_figures.py).

Usage (from the repo root):
    .venv/Scripts/python -m Algorytms.redraw_figures
"""
import json
import subprocess
import sys

import pandas as pd
import torch

from Algorytms.common.data import RESULTS_DIR, ROOT
from Algorytms.common.plots import plot_error_vs_horizon, plot_training_curve

MODULES = [["Algorytms.kalman.sweep", "--plot"], ["Algorytms.kalman.sweep", "--fine", "--plot"], ["Algorytms.particle.sweep", "plot"], ["Algorytms.particle.run", "report"],
           ["Algorytms.compare_models"], ["Algorytms.lstm.run"], ["Algorytms.transformer.run"], ["Algorytms.depth.run"], ["Algorytms.benchmark"],
           ["Algorytms.collect_figures"]]


def model_figures():
    for f in sorted(RESULTS_DIR.rglob("horizon_stats.csv")):
        d = f.parent
        if d.name in ("comparison", "benchmark") or not (d / "params.json").exists():
            continue
        p = json.loads((d / "params.json").read_text(encoding="utf-8"))
        plot_error_vs_horizon(pd.read_csv(f), f"{p['label']}: mean prediction error vs horizon "
                                              f"({len(p['test_trajectories'])} test trajectories)", d / "error_vs_horizon.png")
        print("redrawn", (d / "error_vs_horizon.png").relative_to(ROOT))


def training_figures():
    for f in sorted((RESULTS_DIR / "gru").glob("*/history.json")):
        h = json.loads(f.read_text())
        plot_training_curve(h["history"], h["best_epoch"], f"GRU {f.parent.name}: training", f.parent / "training_curve.png")
        print("redrawn", (f.parent / "training_curve.png").relative_to(ROOT))
    for study in ("lstm", "transformer"):
        d = RESULTS_DIR / study / "best"
        p = json.loads((d / "params.json").read_text(encoding="utf-8"))
        ck = torch.load(RESULTS_DIR / study / p["variant"] / f"seed{p['seed']}" / "model.pt", weights_only=False)
        plot_training_curve(ck["history"], p["best_epoch"], f"{p['label']}, seed {p['seed']}: training",
                            d / "training_curve.png")
        print("redrawn", (d / "training_curve.png").relative_to(ROOT))


def main():
    model_figures()
    training_figures()
    for m in MODULES:
        print("running", " ".join(m), flush=True)
        subprocess.run([sys.executable, "-m", *m], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
