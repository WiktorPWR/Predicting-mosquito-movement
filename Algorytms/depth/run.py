"""Evaluate the depth study (2 / 3 stacked layers) against the 1-layer models of the LSTM vs GRU study.

Same test windows and protocol as Algorytms/lstm/run.py (every measured frame of the 20 benchmark trajectories with
>= 100 displacements of history, measured targets only). Reported: mean error at 0.1 / 0.5 / 1 / 2 / 5 s, mean ± std
over the 5 seeds. The 1-layer references (GRU baseline, LSTM B) are read from Results/lstm/, not retrained.

Decision rule (as in the other studies): a deeper network differs from its 1-layer reference only when
|difference of the means| is larger than the spread between seeds (the larger of the two standard deviations).

Usage (from the repo root; runs not trained yet are skipped):
    python -m Algorytms.depth.run [--jobs 6]
Writes Results/depth/: results.md, error_vs_horizon.png, relative_to_gru.png; per run <variant>/seed<k>/eval.json
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from Algorytms.common import data
from Algorytms.depth.model import REFERENCE, SEEDS, VARIANTS
from Algorytms.depth.train import OUT_DIR
from Algorytms.lstm import run as lstm_run
from Algorytms.lstm.model import N_IN, VARIANTS as LSTM_VARIANTS, RNNNet, load, n_params, weights_bytes
from Algorytms.lstm.run import BASE, CV, CV_LABEL, fmt, mean_std, plot_curves, score, verdict
from Algorytms.lstm.train import OUT_DIR as LSTM_DIR

REFS = (BASE, "lstm_b")
STEPS = (10, 50, 100, 200, 500)
METRICS = [(f"h{s}", f"{s / 100:g} s") for s in STEPS]


def evaluate_one(job):
    v, s = job
    torch.set_num_threads(1)
    d = OUT_DIR / v / f"seed{s}"
    res = score(load(d / "model.pt", f"{v}_seed{s}", VARIANTS[v]["label"]), data.test_set())
    (d / "eval.json").write_text(json.dumps(res), encoding="utf-8")
    return f"{v} seed {s}: 0.1 s {res['fde']:.3f}  1 s {res['e100']:.2f}  5 s {res['e500']:.1f} cm"


def evaluate_all(jobs):
    todo = [(v, s) for v in VARIANTS for s in SEEDS
            if (OUT_DIR / v / f"seed{s}" / "model.pt").exists() and not (OUT_DIR / v / f"seed{s}" / "checkpoint.pt").exists()
            and not (OUT_DIR / v / f"seed{s}" / "eval.json").exists()]
    with ProcessPoolExecutor(max(1, min(jobs, len(todo) or 1))) as pool:
        for line in pool.map(evaluate_one, todo):
            print(line, flush=True)


def runs_of(folder):
    """eval.json of every seed, with the mean error at the reported horizons added as h10, h50, ..."""
    runs, epochs = [], []
    for s in SEEDS:
        d = folder / f"seed{s}"
        if (d / "eval.json").exists():
            r = json.loads((d / "eval.json").read_text())
            runs.append({**r, **{f"h{k}": r["curve"][k - 1] for k in STEPS}})
            h = [e["val_loss"] for e in json.loads((d / "history.json").read_text())["history"]]
            epochs.append((len(h), int(np.argmin(h)) + 1))
    return runs, epochs


def collect():
    res = {}
    if (LSTM_DIR / CV / "eval.json").exists():
        r = json.loads((LSTM_DIR / CV / "eval.json").read_text())
        res[CV] = dict(label=CV_LABEL, runs=[{**r, **{f"h{k}": r["curve"][k - 1] for k in STEPS}}], epochs=[])
    for name in REFS:
        runs, epochs = runs_of(LSTM_DIR / name)
        if runs:
            res[name] = dict(label=LSTM_VARIANTS[name]["label"] + ", 1 layer", runs=runs, epochs=epochs)
    for name, v in VARIANTS.items():
        runs, epochs = runs_of(OUT_DIR / name)
        if runs:
            res[name] = dict(label=v["label"], runs=runs, epochs=epochs)
    return res


def timing(folder, kind):
    f = folder / f"timing_{kind}.json"
    return json.loads(f.read_text())["variants"] if f.exists() else {}


def write_table(res, path):
    lap = {**timing(LSTM_DIR, "laptop"), **timing(OUT_DIR, "laptop")}
    rasp = {**timing(LSTM_DIR, "raspberry"), **timing(OUT_DIR, "raspberry")}
    n = next(iter(res.values()))["runs"][0]["n_origins"]
    lines = ["# Depth study: 1 vs 2 vs 3 stacked layers\n",
             f"Benchmark: 20 test trajectories, {n} prediction origins (same windows as the LSTM and transformer "
             "studies), measured targets only. Mean error in cm, mean ± std over the seeds. The 1-layer models come "
             "from Results/lstm/. Time: one network call, batch 1, one CPU thread.\n",
             "| model | layers | seeds | param. | " + " | ".join(l for _, l in METRICS)
             + " | time laptop [ms] | time Raspberry [ms] | weights [kB] | epochs (best) |",
             "|---" * (len(METRICS) + 8) + "|"]
    for name, m in res.items():
        cells = [fmt(*mean_std(m["runs"], k), 2) for k, _ in METRICS]
        if name == CV:
            lines.append(f"| {m['label']} | – | – | 0 | " + " | ".join(cells) + " | – | – | – | – |")
            continue
        v = VARIANTS.get(name) or LSTM_VARIANTS[name]
        layers = v.get("layers", 1)
        net = RNNNet(v["cell"], N_IN[v["inp"]], v["hidden"], layers=layers)
        t = lambda d: f"{d[name]['call_ms']:.3f}" if name in d else "not measured yet"
        ep = np.array(m["epochs"])
        lines.append(f"| {m['label']} | {layers} | {len(m['runs'])} | {n_params(net)} | " + " | ".join(cells)
                     + f" | {t(lap)} | {t(rasp)} | {weights_bytes(net) / 1024:.1f} | "
                       f"{ep[:, 0].mean():.0f} ({ep[:, 1].mean():.0f}) |")
    pairs = [(n, REFERENCE[n], f"{res[n]['label']} vs 1 layer") for n in VARIANTS if n in res and REFERENCE[n] in res]
    pairs += [(f"{c}_l3", f"{c}_l2", f"{c.upper().replace('_', ' ')}: 3 vs 2 layers") for c in ("gru", "lstm_b")
              if f"{c}_l3" in res and f"{c}_l2" in res]
    if pairs:
        lines += ["\n## Decision rule (first model − second model)\n",
                  "Difference of the means in cm; better / worse only when larger than the spread between seeds "
                  "(larger of the two std). Negative = the deeper network has the smaller error.\n",
                  "| comparison | " + " | ".join(l for _, l in METRICS) + " |", "|---" * (len(METRICS) + 1) + "|"]
        lines += [f"| {q} | " + " | ".join(verdict(res, a, b, k) for k, _ in METRICS) + " |" for a, b, q in pairs]
    lines += ["\n![error vs horizon](error_vs_horizon.png)\n", "![relative to GRU](relative_to_gru.png)\n"]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4, help="models evaluated in parallel (one CPU thread each)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    evaluate_all(args.jobs)
    res = collect()
    if BASE not in res or not any(n in res for n in VARIANTS):
        print("nothing to compare yet (needs Results/lstm/gru_base/*/eval.json and at least one evaluated deep model)")
        return
    lstm_run.SEEDS = SEEDS
    plot_curves(res, OUT_DIR / "error_vs_horizon.png", title="Depth study")
    plot_curves(res, OUT_DIR / "relative_to_gru.png", relative=True)
    write_table(res, OUT_DIR / "results.md")
    print((OUT_DIR / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
