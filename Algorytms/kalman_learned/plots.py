"""Figures of the learned Kalman filters (Results/kalman_learned/*.png), from the cached steps and test results.

    relative_linear.png       linear filters (A, B, C, D, CA, IMM) relative to the previous Kalman CV, test set
    relative_imm_zuo.png      IMM thresholds and the Zuo models relative to the previous Kalman CV, test set
    em_convergence.png        EM: log-likelihood and q per axis over the iterations (CV and CA)
    em_vs_prediction.png      CV EM: log-likelihood and validation 0.1 s error after every 5th iteration
    grid_heatmap.png          method B: validation 0.1 s error over q and the r scale
    optuna_trials.png         method D: validation 0.1 s error of every trial against its three parameters
    imm_grid.png              IMM, method B: validation error of straight / turn origins against q
    segmentation.png          straight / turn labels on one test trajectory and the share of straight frames
    zuo_alpha.png             Zuo model: learned alpha(s) of all / active / idle flights over the speed histogram

Usage (from the repo root):
    .venv/Scripts/python -m Algorytms.kalman_learned.plots
"""
import numpy as np
import pandas as pd

from Algorytms.common import data
from Algorytms.common.data import RESULTS_DIR
from Algorytms.common.plots import (INK, INK2, MUTED, SERIES, MARKERS, _fig, _style, plot_heatmap, plot_model_ratio,
                                    plt, points)
from Algorytms.kalman_learned import core, imm, zuo
from Algorytms.kalman_learned.run import MAIN_THRESHOLD, OUT, THRESHOLDS, load

REF = "Kalman CV 0.250 m/s (sweep)"


def _stats(name):
    return pd.read_csv(RESULTS_DIR / "kalman_learned" / name / "horizon_stats.csv")


def relative():
    ref = pd.read_csv(RESULTS_DIR / "kalman" / "cv_0.250mps" / "horizon_stats.csv")
    a = {REF: ref, "CV, gradient (A)": _stats("cv_grad"), "CV, grid (B)": _stats("cv_grid"), "CV, EM (C)": _stats("cv_em"),
         "CV, adaptive Q (D)": _stats("cv_adaptive"), "CA, EM (C)": _stats("ca_em"),
         f"IMM, EM (C, {MAIN_THRESHOLD:g} deg)": _stats(f"imm_em_{MAIN_THRESHOLD:g}"),
         f"IMM, grid (B, {MAIN_THRESHOLD:g} deg)": _stats(f"imm_grid_{MAIN_THRESHOLD:g}")}
    plot_model_ratio(a, REF, OUT / "relative_linear.png", lo=0.5, hi=3.0)
    b = {REF: ref, **{f"IMM, EM ({t:g} deg)": _stats(f"imm_em_{t:g}") for t in THRESHOLDS},
         "Zuo EKF (active)": _stats("zuo_ekf"), "Zuo IMM (CV + EKF)": _stats("zuo_imm"), "Zuo Monte Carlo": _stats("zuo_mc")}
    plot_model_ratio(b, REF, OUT / "relative_imm_zuo.png", lo=0.5, hi=3.0)


def em_convergence():
    fig, axes = _fig(2, 2, figsize=(12, 7))
    for k, name in enumerate(("cv_em", "ca_em")):
        h = load(name)["history"]
        it = [d["iteration"] for d in h]
        ll = np.array([d["loglik"] for d in h])
        points(axes[0, k], it, ll - ll[-1], SERIES[0], "o", ms=4)
        axes[0, k].set_yscale("symlog", linthresh=10)
        axes[0, k].set_ylabel("log-likelihood - final", color=INK2)
        axes[0, k].set_title(f"{name.split('_')[0].upper()}: EM log-likelihood", color=INK, loc="left", fontsize=11)
        q = np.array([d["q"] for d in h])
        for a, ax_name in enumerate("xyz"):
            points(axes[1, k], it, q[:, a], SERIES[a], MARKERS[a], f"q {ax_name}", ms=4)
        axes[1, k].set_yscale("log")
        axes[1, k].set_xlabel("EM iteration", color=INK2)
        axes[1, k].set_ylabel("q [cm$^2$/s$^3$]" if k == 0 else "q [cm$^2$/s$^5$]", color=INK2)
        axes[1, k].legend(frameon=False, fontsize=9)
    for ax in axes.flat:
        _style(ax)
    fig.tight_layout(); fig.savefig(OUT / "em_convergence.png", dpi=120); plt.close(fig)


def em_vs_prediction(every=5):
    """CV filter with the parameters of every `every`-th EM iteration: log-likelihood (what EM maximises) and the
    validation error of the 0.1 s prediction (what the benchmark measures)."""
    h = load("cv_em")["history"]
    val = core.make_batches(core.split_seqs("val"))
    its = [1] + list(range(every, len(h) + 1, every))
    err = [core.objective(val, "cv", h[i - 1]["q"], h[i - 1]["r"]) for i in its]
    ll = [h[i - 1]["loglik"] for i in its]
    (OUT / "learned" / "cv_em_val_by_iteration.json").write_text(
        pd.DataFrame(dict(iteration=its, loglik=ll, val_cm_0_1s=err)).to_json(orient="records", indent=1))
    fig, (a, b) = _fig(1, 2, figsize=(12, 4.2))
    points(a, its[1:], np.array(ll[1:]) / 1e6, SERIES[0], "o", ms=5)
    a.set_ylabel("log-likelihood of the training set [10$^6$]", color=INK2)
    a.set_title("What EM maximises", color=INK, loc="left", fontsize=11)
    points(b, its, err, SERIES[1], "s", ms=5)
    b.axhline(load("cv_grid")["best"]["val_cm"], color=MUTED, lw=1, ls="--")
    b.annotate("grid search (B)", (its[-1], load("cv_grid")["best"]["val_cm"]), textcoords="offset points",
               xytext=(-80, 6), color=INK2, fontsize=9)
    b.set_ylabel("validation error 0.1 s [cm]", color=INK2)
    b.set_title("What the prediction needs", color=INK, loc="left", fontsize=11)
    for ax in (a, b):
        ax.set_xlabel("EM iteration (CV filter)", color=INK2)
        _style(ax)
    fig.tight_layout(); fig.savefig(OUT / "em_vs_prediction.png", dpi=120); plt.close(fig)


def grid_heatmap():
    g = pd.DataFrame(load("cv_grid")["grid"])
    g["q"] = g["q"].round(1)
    plot_heatmap(g, "r_scale", "q", "val_cm", "r scale (x measurement-noise variance from the data)",
                 "q [cm$^2$/s$^3$]", "Method B: validation error of the 0.1 s prediction [cm]", OUT / "grid_heatmap.png",
                 fmt="{:.3f}", clip=1.3)


def optuna_trials():
    p = load("cv_adaptive")
    t = pd.DataFrame(p["trials"])
    fig, axes = _fig(1, 3, figsize=(13, 4.2), sharey=True)
    best = t["val_cm"].idxmin()
    for ax, col, lab in zip(axes, ("c", "threshold", "boost"),
                            ("base Q multiplier c (Q = c q_EM)", "NIS threshold", "boost factor")):
        points(ax, t[col], t["val_cm"], SERIES[0], "o", ms=4, alpha=0.6)
        points(ax, [t[col][best]], [t["val_cm"][best]], SERIES[1], "D", ms=8, label="best trial")
        ax.set_xscale("log")
        ax.set_xlabel(lab, color=INK2)
        _style(ax)
    axes[0].set_ylabel("validation error 0.1 s [cm]", color=INK2)
    lo = t["val_cm"].min()
    axes[0].set_ylim(lo * 0.99, lo * 1.25)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"Method D (Optuna, {len(t)} trials): adaptive Q", color=INK, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(OUT / "optuna_trials.png", dpi=120); plt.close(fig)


def imm_grid():
    g = load(f"imm_grid_{MAIN_THRESHOLD:g}")["grid"]
    fig, ax = _fig(figsize=(8, 4.5))
    for k, mode in enumerate(("straight", "turn")):
        d = pd.DataFrame(g[mode]["grid"])
        points(ax, d["q"], d["val_cm"], SERIES[k], MARKERS[k], f"{mode} origins", ms=6)
        b = g[mode]["best"]
        ax.annotate(f"best q = {b['q']:.3g}", (b["q"], b["val_cm"]), textcoords="offset points", xytext=(6, -14),
                    color=INK2, fontsize=9)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("q [cm$^2$/s$^3$]", color=INK2)
    ax.set_ylabel("validation error 0.1 s [cm]", color=INK2)
    ax.set_title(f"IMM, method B: q of each mode ({MAIN_THRESHOLD:g} deg segmentation)", color=INK, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout(); fig.savefig(OUT / "imm_grid.png", dpi=120); plt.close(fig)


def segmentation():
    tr = data.test_set()[0]
    n = min(len(tr.pos), 1500)
    p = tr.pos[:n]
    lab = imm.straight_labels(p, MAIN_THRESHOLD)
    seqs = core.split_seqs("train")
    share = [np.mean(np.concatenate([imm.straight_labels(q, t) for q, _ in seqs])) for t in THRESHOLDS]
    fig, (a, b) = _fig(1, 2, figsize=(13, 5), gridspec_kw=dict(width_ratios=[2.2, 1]))
    for k, (m, name) in enumerate(((lab, "straight"), (~lab, "turn"))):
        a.scatter(p[m, 0], p[m, 1], s=3, color=SERIES[k], label=name)
    a.set_aspect("equal")
    a.set_xlabel("x [cm]", color=INK2); a.set_ylabel("y [cm]", color=INK2)
    a.set_title(f"Trajectory {tr.tid}, first {n * core.DT:g} s: labels at {MAIN_THRESHOLD:g} deg", color=INK, loc="left",
                fontsize=11)
    a.legend(frameon=False, fontsize=9, markerscale=4)
    bars = b.bar([f"{t:g} deg" for t in THRESHOLDS], 100 * np.array(share), color=SERIES[0], width=0.55, zorder=3)
    for r, s in zip(bars, share):
        b.text(r.get_x() + r.get_width() / 2, 100 * s + 1, f"{100 * s:.0f} %", ha="center", color=INK2, fontsize=9)
    b.set_ylabel("straight frames in the training set [%]", color=INK2)
    b.set_xlabel("angle threshold (window +-0.05 s, runs >= 0.2 s)", color=INK2)
    b.set_ylim(0, 100)
    for ax in (a, b):
        _style(ax)
    fig.tight_layout(); fig.savefig(OUT / "segmentation.png", dpi=120); plt.close(fig)


def zuo_alpha():
    z = load("zuo")
    s = np.linspace(0.02, 1.4, 300)
    smp = zuo.samples(core.split_seqs("train"))
    speed = np.concatenate([np.linalg.norm(v, axis=1) for v, _ in smp])
    fig, (a, b) = _fig(2, 1, figsize=(9, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
    for k, (key, name) in enumerate((("all", "all flights"), ("active", "active mode"), ("idle", "idle mode"))):
        d = z[key]
        al = zuo.Alpha(d["w"], d["basis"])
        extra = f", {d['n_traj']} trajectories" if "n_traj" in d else ""
        a.plot(s, al(s), color=SERIES[k], lw=2, label=f"{name}{extra} (Delta {d['delta']:.2f} m$^2$/s$^3$)")
    a.axhline(0, color=MUTED, lw=0.8)
    a.set_ylabel("alpha(s) [1/s]  (>0 speeds up, <0 slows down)", color=INK2)
    a.set_title("Zuo et al. model learned from the training set: force along the flight direction", color=INK,
                loc="left", fontsize=11)
    a.legend(frameon=False, fontsize=9)
    b.hist(speed, bins=np.linspace(0, 1.4, 57), color=SERIES[0], alpha=0.6)
    b.set_xlabel("speed s [m/s]", color=INK2); b.set_ylabel("samples", color=INK2)
    for ax in (a, b):
        _style(ax)
    fig.tight_layout(); fig.savefig(OUT / "zuo_alpha.png", dpi=120); plt.close(fig)


def main():
    for f in (relative, em_convergence, em_vs_prediction, grid_heatmap, optuna_trials, imm_grid, segmentation,
              zuo_alpha):
        f()
        print("done", f.__name__)


if __name__ == "__main__":
    main()
