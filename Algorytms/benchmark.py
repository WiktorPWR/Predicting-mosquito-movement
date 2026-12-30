"""Final benchmark: the selected model of every algorithm, side by side.

Participants (each already evaluated with the common protocol, Algorytms/README.md):
    Kalman filter (swept setting, the reference), Kalman filter learned by gradient (method A), particle filter,
    linear autoregression, GRU, LSTM, transformer, Zuo et al. free-flight model (Monte Carlo)
Every model was tuned / selected on training and validation data only; this compares them on the 20 benchmark
trajectories (~72 000 prediction origins per horizon, horizons 10 ms ... 5 s).

Writes Results/benchmark/:
    tables.md                   mean / median / p95 / max error and share within 5 / 10 cm per horizon (best in bold),
                                best model per horizon, model properties
    mean_error_vs_horizon.png   mean error vs horizon (log), one line per model
    median_error_vs_horizon.png
    p95_error_vs_horizon.png
    relative_to_kalman.png      mean error / Kalman filter's mean error
    within_10cm.png             share of predictions within 10 cm vs horizon
The interpretation is in Results/benchmark/README.md (written by hand from these tables).

Usage (from the repo root):
    .venv/Scripts/python -m Algorytms.benchmark
"""
import json

import numpy as np
import pandas as pd

from Algorytms.common.data import FRAME_S, RESULTS_DIR
from Algorytms.common.evaluation import TABLE_STEPS
from Algorytms.common.plots import (INK, INK2, MARKERS, SERIES, SURFACE, _fig, _style, dodge, horizon_axis, plt,
                                    points, report_rows)

OUT = RESULTS_DIR / "benchmark"
# result folder, short name, colour index in SERIES (= index in compare_models.MAIN_MODELS, the viewer's colours)
# hollow: a variant of the algorithm above it (same colour, hollow marker)
MODELS = [
    ("kalman/cv_0.250mps", "Kalman filter", 0),
    ("kalman_learned/cv_grad", "Kalman filter, learned (A)", 0),
    ("particle/best", "Particle filter", 1),
    ("baselines/linear_ar", "Linear autoregression", 3),
    ("gru/disp_h32_k10", "GRU", 4),
    ("lstm/best", "LSTM", 5),
    ("transformer/best", "Transformer", 6),
    ("kalman_learned/zuo_mc", "Zuo model (Monte Carlo)", 7),
]
HOLLOW = {"Kalman filter, learned (A)": "s"}
REF = "Kalman filter"
# what each model needs at run time: parameters and the time of one network call (batch 1, one CPU thread, laptop)
TIMING = {"GRU": ("lstm", "gru_base"), "LSTM": ("lstm", "lstm_b"), "Transformer": ("transformer", "tf_t3")}
PARAMS = {"Kalman filter": "1 tuning value (+ measured noise)",
          "Kalman filter, learned (A)": "6 values (q, r per axis), learned by gradient",
          "Particle filter": "4 tuning values, 5 000 particles",
          "Linear autoregression": "183 coefficients",
          "Zuo model (Monte Carlo)": "alpha(s): 4 weights, Delta; 100 simulations"}
METRICS = [("mean_cm", "Mean error [cm]", "{:.2f}"), ("median_cm", "Median error [cm]", "{:.2f}"),
           ("p95_cm", "95th percentile [cm]", "{:.2f}"), ("max_cm", "Maximum error [cm]", "{:.2f}"),
           ("within_5cm_%", "Share within 5 cm [%]", "{:.1f}"), ("within_10cm_%", "Share within 10 cm [%]", "{:.1f}")]
HIGHER_BETTER = ("within_5cm_%", "within_10cm_%")


def load():
    stats, info = {}, {}
    for folder, name, color in MODELS:
        stats[name] = pd.read_csv(RESULTS_DIR / folder / "horizon_stats.csv")
        info[name] = dict(folder=folder, color=SERIES[color], marker=HOLLOW.get(name, MARKERS[color]),
                          hollow=name in HOLLOW,
                          label=json.loads((RESULTS_DIR / folder / "params.json").read_text(encoding="utf-8"))["label"])
    return stats, info


def fmt(v, f):
    return f"{v:.3g}" if v >= 1e4 else f.format(v)


def plot_lines(stats, info, col, ylabel, title, path, log=True, clip=1000, ratio_to=None):
    """Values at the reported horizons (0.1 / 0.5 / 1 / 2 / 5 s), one marker per model, side by side."""
    fig, ax = _fig(figsize=(11, 5.8))
    rows = report_rows()
    ref = stats[ratio_to][col].to_numpy()[rows] if ratio_to else 1.0
    clipped = False
    for k, (name, st) in enumerate(stats.items()):
        y = st[col].to_numpy()[rows] / ref
        over = bool(np.nanmax(y) > clip)
        clipped |= over
        points(ax, np.arange(len(rows)) + dodge(k, len(stats)), np.minimum(y, clip * 1.5), info[name]["color"],
               info[name]["marker"], name + (" (diverges, off the axis)" if over else ""), ms=7,
               hollow=info[name]["hollow"])
    horizon_axis(ax)
    if log:
        ax.set_yscale("log")
    if clipped:
        ax.set_ylim(top=clip)
    if ratio_to:      # the reference itself sits at 1; plain tick labels instead of 10^x
        ax.axhline(1, color=INK2, lw=0.8, zorder=0)
        ticks = [0.4, 0.5, 0.6, 0.8, 1, 1.5, 2, 3]
        ax.set_ylim(0.4, clip)
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_title(title, color=INK, loc="left")
    _style(ax)
    ax.legend(frameon=False, labelcolor=INK, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=120, facecolor=SURFACE); plt.close(fig)


def properties(info):
    rows = ["| model | configuration | parameters | network call [ms] |", "|---|---|---|---|"]
    for name in info:
        if name in TIMING:
            study, variant = TIMING[name]
            t = json.loads((RESULTS_DIR / study / "timing_laptop.json").read_text())["variants"][variant]
            p, ms = f"{t['params']:,}".replace(",", " ") + f" ({t['weights_bytes'] / 1024:.1f} kB)", f"{t['call_ms']:.2f}"
        else:
            p, ms = PARAMS[name], "–"
        rows.append(f"| {name} | {info[name]['label']} | {p} | {ms} |")
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stats, info = load()
    cols = [f"{s * FRAME_S:g} s" for s in TABLE_STEPS]
    md = ["# Final benchmark: tables\n",
          "Selected model of every algorithm on the 20 benchmark trajectories; every measured frame after 1 s of "
          f"history is a prediction origin ({int(stats[REF]['n'].iloc[0])} at 10 ms). Position error in cm. "
          "Bold = best model for that horizon. Interpretation: [README.md](README.md).\n",
          "## Participants\n"] + properties(info)
    for col, title, f in METRICS:
        t = pd.DataFrame({n: st.set_index("step").loc[TABLE_STEPS, col].to_numpy() for n, st in stats.items()}, index=cols).T
        t = t.round(1 if col in HIGHER_BETTER else 2)       # ties at the shown precision are all bold
        best = t.max() if col in HIGHER_BETTER else t.min()
        md += [f"\n## {title}\n", "| model | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
        for name, r in t.iterrows():
            md.append(f"| {name} | " + " | ".join(f"**{fmt(v, f)}**" if v == best[c] else fmt(v, f) for c, v in r.items()) + " |")
    # winner per horizon over all 500 horizons, as ranges
    mean = pd.DataFrame({n: st["mean_cm"].to_numpy() for n, st in stats.items()}, index=stats[REF]["horizon_s"])
    win, ranges = mean.idxmin(axis=1), []
    for h, w in win.items():
        if ranges and ranges[-1][2] == w:
            ranges[-1][1] = h
        else:
            ranges.append([h, h, w])
    md += ["\n## Best model (lowest mean error) per horizon\n", "| horizons | best model |", "|---|---|"]
    md += [f"| {a:g} – {b:g} s | {w} |" for a, b, w in ranges]
    (OUT / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    plot_lines(stats, info, "mean_cm", "mean position error [cm] (log scale)",
               "Final benchmark: mean error", OUT / "mean_error_vs_horizon.png")
    plot_lines(stats, info, "median_cm", "median position error [cm] (log scale)",
               "Final benchmark: median error", OUT / "median_error_vs_horizon.png")
    plot_lines(stats, info, "p95_cm", "95th percentile of the error [cm] (log scale)",
               "Final benchmark: 95th percentile of the error", OUT / "p95_error_vs_horizon.png")
    plot_lines(stats, info, "mean_cm", "mean error / Kalman filter's mean error (log scale)",
               "Final benchmark: error relative to the Kalman filter (below 1 = better)", OUT / "relative_to_kalman.png",
               clip=3, ratio_to=REF)
    plot_lines(stats, info, "within_10cm_%", "predictions within 10 cm [%]",
               "Final benchmark: share of predictions within 10 cm of the true position", OUT / "within_10cm.png",
               log=False, clip=1e9)
    print("\n".join(md[:9]))
    print(f"\nbest per horizon: " + "; ".join(f"{a:g}-{b:g} s {w}" for a, b, w in ranges))


if __name__ == "__main__":
    main()
