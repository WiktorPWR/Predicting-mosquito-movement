"""Every evaluated model side by side: tables (mean, maximum, median, 95th percentile) and box plots.

Results/all_models/
    all_results.md                tables per statistic for all models at 9 horizons + how to read the box plots
    boxplots_<h>s.png             one figure per horizon (0.1, 0.5, 1, 2, 5 s): one box per model, grouped by algorithm
    boxplots_selected.png         the 8 models of the final benchmark at the five horizons

Statistics per horizon come from the evaluation on the 20 test trajectories (common/evaluation.py):
mean, maximum, 25th / 50th / 75th / 95th percentile of the position error over all ~72 000 prediction origins.
Models trained with 5 seeds (LSTM vs GRU study, transformers, depth): the statistics of every seed are computed
once from its model.pt (cached in <variant>/seed<k>/horizon_stats.csv) and then averaged over the seeds, so e.g.
"maximum" of such a model is the mean over seeds of the largest error of each seed.

Usage (from the repo root; the first run evaluates the 70 seed models, ~30 min with 4 jobs):
    .venv/Scripts/python -m Algorytms.all_results [--jobs 4]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from Algorytms.common.data import RESULTS_DIR
from Algorytms.common.plots import INK, INK2, MUTED, SERIES, SURFACE, _fig, _style, plt

OUT = RESULTS_DIR / "all_models"
STEPS = [1, 5, 10, 20, 50, 100, 200, 300, 500]
BOX_STEPS = [10, 50, 100, 200, 500]
COLS = ["mean_cm", "max_cm", "p25_cm", "median_cm", "p75_cm", "p95_cm"]
GREY = "#898781"
C_KAL, C_ZUO, C_GRU, C_LSTM, C_TF, C_DEPTH = SERIES[0], SERIES[7], SERIES[4], SERIES[5], SERIES[6], SERIES[3]

# (family, [(name, variant, kind, path, color)]); kind: "one" = Results/<path>/horizon_stats.csv,
# "seeds:<study>" = Results/<study>/<path>/seed*/ (5 seeds)
FAMILIES = [
    ("Modele odniesienia", [
        ("Stała prędkość", "brak parametrów", "one", "baselines/constant_velocity", GREY),
        ("Autoregresja liniowa", "najmniejsze kwadraty", "one", "baselines/linear_ar", GREY)]),
    ("Filtr Kalmana i filtr cząsteczkowy", [
        ("Kalman CV", "przegląd (0,250 m/s)", "one", "kalman/cv_0.250mps", C_KAL),
        ("Kalman CV", "A gradient", "one", "kalman_learned/cv_grad", C_KAL),
        ("Kalman CV", "B siatka", "one", "kalman_learned/cv_grid", C_KAL),
        ("Kalman CV", "C EM", "one", "kalman_learned/cv_em", C_KAL),
        ("Kalman CV, adaptacyjne Q", "D Optuna", "one", "kalman_learned/cv_adaptive", C_KAL),
        ("Kalman CA", "C EM", "one", "kalman_learned/ca_em", C_KAL),
        ("IMM prosta/zakręt 5°", "C EM", "one", "kalman_learned/imm_em_5", C_KAL),
        ("IMM prosta/zakręt 10°", "C EM", "one", "kalman_learned/imm_em_10", C_KAL),
        ("IMM prosta/zakręt 20°", "C EM", "one", "kalman_learned/imm_em_20", C_KAL),
        ("IMM prosta/zakręt 10°", "B siatka", "one", "kalman_learned/imm_grid_10", C_KAL),
        ("Filtr cząsteczkowy", "przegląd", "one", "particle/best", C_KAL)]),
    ("Model Zuo i in.", [
        ("Zuo EKF (tryb aktywny)", "regresja bayesowska + EM", "one", "kalman_learned/zuo_ekf", C_ZUO),
        ("Zuo IMM (CV + EKF)", "regresja bayesowska + EM", "one", "kalman_learned/zuo_imm", C_ZUO),
        ("Zuo Monte Carlo", "regresja bayesowska + EM", "one", "kalman_learned/zuo_mc", C_ZUO)]),
    ("GRU (1 seed)", [
        ("GRU tylko prędkości, 1 krok", "h32, okno 20", "one", "gru/disp_h32", C_GRU),
        ("GRU poz.+prędk.+przysp., 1 krok", "h32, okno 20", "one", "gru/full_h32", C_GRU),
        ("GRU tylko pozycje, 1 krok", "h32, okno 20", "one", "gru/posonly_h32", C_GRU),
        ("GRU pozycja+prędkość, 1 krok", "h32, okno 20", "one", "gru/pos_h32", C_GRU),
        ("GRU prędkości, 1 krok", "h16", "one", "gru/disp_h16", C_GRU),
        ("GRU prędkości, 1 krok", "h64", "one", "gru/disp_h64", C_GRU),
        ("GRU prędkości, 1 krok", "okno 10", "one", "gru/disp_h32_w10", C_GRU),
        ("GRU prędkości, 1 krok", "okno 50", "one", "gru/disp_h32_w50", C_GRU),
        ("GRU prędkości, 1 krok", "okno 100", "one", "gru/disp_h32_w100", C_GRU),
        ("GRU prędkości, 10 kroków", "h32, okno 20 (wybrana)", "one", "gru/disp_h32_k10", C_GRU)]),
    ("Badanie LSTM vs GRU (średnia z 5 seedów)", [
        ("GRU bazowa", "h32", "seeds:lstm", "gru_base", C_GRU),
        ("LSTM A", "h32", "seeds:lstm", "lstm_a", C_LSTM),
        ("LSTM A'", "h28 (ta sama liczba param.)", "seeds:lstm", "lstm_a28", C_LSTM),
        ("LSTM B", "wejście 6 (z przysp.)", "seeds:lstm", "lstm_b", C_LSTM),
        ("GRU-B", "wejście 6 (z przysp.)", "seeds:lstm", "gru_b", C_GRU),
        ("LSTM C", "okno 50", "seeds:lstm", "lstm_c50", C_LSTM),
        ("LSTM C", "okno 100", "seeds:lstm", "lstm_c100", C_LSTM)]),
    ("Transformer (średnia z 5 seedów)", [
        ("Transformer T1", "d 20, okno 20", "seeds:transformer", "tf_t1", C_TF),
        ("Transformer T2", "d 32, okno 20", "seeds:transformer", "tf_t2", C_TF),
        ("Transformer T3", "d 20, okno 1 s w patchach", "seeds:transformer", "tf_t3", C_TF)]),
    ("Głębsze sieci (średnia z 5 seedów)", [
        ("GRU 2 warstwy", "h32", "seeds:depth", "gru_l2", C_DEPTH),
        ("GRU 3 warstwy", "h32", "seeds:depth", "gru_l3", C_DEPTH),
        ("LSTM B 2 warstwy", "h32", "seeds:depth", "lstm_b_l2", C_DEPTH),
        ("LSTM B 3 warstwy", "h32", "seeds:depth", "lstm_b_l3", C_DEPTH)]),
    ("Modele wybrane do benchmarku (1 seed)", [
        ("LSTM B, seed 4", "wybrany", "one", "lstm/best", C_LSTM),
        ("Transformer T3, seed 3", "wybrany", "one", "transformer/best", C_TF)]),
]
# the final benchmark (Algorytms/benchmark.py): name shown in the figure, path
SELECTED = [("Kalman 0,250 m/s", "kalman/cv_0.250mps", C_KAL), ("Kalman uczony (A)", "kalman_learned/cv_grad", C_KAL),
            ("Filtr cząsteczkowy", "particle/best", C_KAL), ("Autoregresja liniowa", "baselines/linear_ar", GREY),
            ("GRU", "gru/disp_h32_k10", C_GRU), ("LSTM", "lstm/best", C_LSTM),
            ("Transformer", "transformer/best", C_TF), ("Model Zuo (Monte Carlo)", "kalman_learned/zuo_mc", C_ZUO)]


# ------------------------------------------------------------------------------------------------ statistics
def seed_dirs(study, variant):
    return sorted((RESULTS_DIR / study / variant).glob("seed*"))


def stats_one(job):
    """Evaluate one seed model on the test set and cache horizon_stats.csv in its folder."""
    study, variant, seed_dir = job
    import torch
    torch.set_num_threads(1)
    from Algorytms.common import data
    from Algorytms.common.evaluation import score
    path = Path(seed_dir) / "model.pt"
    if study == "transformer":
        from Algorytms.transformer.model import load
    else:
        from Algorytms.lstm.model import load
    st = score(load(path, f"{variant}_{Path(seed_dir).name}", variant), data.test_set())[0]
    st.to_csv(Path(seed_dir) / "horizon_stats.csv", index=False)
    return f"{study}/{variant}/{Path(seed_dir).name}"


def compute_missing(jobs):
    todo = [(kind.split(":")[1], path, str(d)) for _, rows in FAMILIES for _, _, kind, path, _ in rows
            if kind.startswith("seeds") for d in seed_dirs(kind.split(":")[1], path)
            if not (d / "horizon_stats.csv").exists()]
    if not todo:
        return
    print(f"evaluating {len(todo)} seed models ({jobs} jobs)", flush=True)
    with ProcessPoolExecutor(jobs) as pool:
        for k, name in enumerate(pool.map(stats_one, todo), 1):
            print(f"  {k}/{len(todo)} {name}", flush=True)


def load_stats(kind, path):
    """DataFrame (index = step 1..500) with the COLS statistics; seed groups: mean over the seeds."""
    if kind == "one":
        d = pd.read_csv(RESULTS_DIR / path / "horizon_stats.csv")
        return d.set_index("step")[COLS]
    study = kind.split(":")[1]
    ds = [pd.read_csv(f / "horizon_stats.csv").set_index("step")[COLS] for f in seed_dirs(study, path)]
    return sum(ds) / len(ds)


def collect():
    return [(fam, [(n, v, color, load_stats(kind, path)) for n, v, kind, path, color in rows]) for fam, rows in FAMILIES]


# ------------------------------------------------------------------------------------------------- tables
def fmt(x, best):
    if x > 1e4:
        s = "rozb."
    else:
        s = f"{x:.2f}" if x < 10 else f"{x:.1f}" if x < 100 else f"{x:.0f}"
    return f"**{s}**" if np.isclose(x, best) else s


def table(fams, col):
    cols = ["0,01", "0,05", "0,1", "0,2", "0,5", "1", "2", "3", "5"]
    vals = np.array([st.loc[STEPS, col].to_numpy() for _, rows in fams for *_, st in rows])
    best = vals.min(0)
    out = ["| model | wariant / metoda | " + " | ".join(c + " s" for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for fam, rows in fams:
        out.append(f"| ***{fam}*** |" + " |" * (len(cols) + 1))
        for n, v, _, st in rows:
            out.append(f"| {n} | {v} | " + " | ".join(fmt(x, b) for x, b in zip(st.loc[STEPS, col], best)) + " |")
    return "\n".join(out)


GUIDE = """## Jak czytać wykres pudełkowy

Dla jednego modelu i jednego horyzontu (np. 1 s) mamy ok. 72 000 błędów, po jednym na każdy punkt startowy
predykcji. Średnia opisuje je jedną liczbą, ale nie mówi, czy model myli się zwykle trochę, czy zwykle mało i raz
na jakiś czas bardzo. Wykres pudełkowy pokazuje cały rozkład tych błędów (poziomo: błąd w cm, **im bardziej w lewo,
tym lepiej**; oś jest logarytmiczna, więc stały odstęp oznacza stały *stosunek* błędów):

| element | co oznacza |
|---|---|
| **lewy brzeg pudełka** | 25. percentyl: w 25 % predykcji błąd jest mniejszy |
| **linia w pudełku** | mediana (50. percentyl): połowa predykcji ma błąd mniejszy, połowa większy; to „typowy” błąd |
| **prawy brzeg pudełka** | 75. percentyl: w 75 % predykcji błąd jest mniejszy |
| **pudełko** | środkowe 50 % predykcji; jego szerokość (rozstęp międzykwartylowy) mówi, jak bardzo błąd się zmienia |
| **wąs po prawej** | sięga do 95. percentyla: tylko 5 % predykcji ma błąd większy |
| **romb** | średnia; jest zwykle na prawo od mediany, bo kilka dużych błędów ją podnosi |
| **krzyżyk** | maksimum: największy błąd ze wszystkich predykcji (najgorszy przypadek) |

Wąsa po lewej nie ma: błąd nie może być mniejszy niż 0 i nikogo nie interesuje, jak mały jest najmniejszy.

Jak porównywać modele:
- **Przesunięcie całego pudełka w lewo** = model jest lepszy w typowym przypadku (porównaj medianę).
- **Szerokie pudełko lub długi wąs** = błąd jest nieprzewidywalny: raz mały, raz duży.
- **Duża odległość między medianą a rombem, albo krzyżyk daleko za wąsem** = kilka rzadkich, bardzo dużych błędów.
  Przy średniej takie przypadki zawyżają wynik, przy medianie nie.
- Dwa modele ze zbliżoną średnią mogą się różnić: jeden ma ciasne pudełko i długi ogon rzadkich pomyłek, drugi
  szerokie pudełko, ale bez skrajnych przypadków. O tym, który lepszy, decyduje zastosowanie: do celowania w komara
  ważne jest, żeby *nigdy* się nie pomylić mocno (maksimum, 95. percentyl), do ogólnego przewidywania lotu wystarcza
  dobry typowy błąd (mediana).
- Wykres dotyczy jednego horyzontu. Ten sam model może być najlepszy na 0,1 s i przeciętny na 5 s.

Uwaga o modelach uczonych 5 razy (z różnymi seedami): ich pudełko jest uśrednione po seedach, czyli każdy kwartyl,
średnia i maksimum to średnia z 5 uczeń. Maksimum jest przez to średnią z pięciu największych błędów, nie jednym
największym błędem ze wszystkich pięciu sieci.
"""


def write_md(fams):
    md = ["# Wszystkie modele: błąd położenia [cm], 20 trajektorii testowych\n",
          "Warianty uczone na 5 seedach: średnia z seedów (patrz uwaga na końcu). Pogrubiono najlepszy wynik w kolumnie. "
          "„rozb.” = model rozbiegł się (błąd powyżej 10 000 cm).\n"]
    for col, title in (("mean_cm", "Średni błąd"), ("max_cm", "Maksymalny błąd (najgorszy przypadek)"),
                       ("median_cm", "Mediana błędu"), ("p95_cm", "95. percentyl błędu")):
        md += [f"\n## {title}\n", table(fams, col)]
    md += ["\n" + GUIDE]
    (OUT / "all_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------ box plots
def box_stats(st, step):
    r = st.loc[step]
    return dict(med=r["median_cm"], q1=r["p25_cm"], q3=r["p75_cm"], whislo=r["p25_cm"], whishi=r["p95_cm"],
                mean=r["mean_cm"], fliers=[])


def draw_boxes(ax, rows, step, xmax=None, label_fontsize=8.5):
    """rows: [(label, color, stats)], None for a gap, or (family name, None, None) for a header; first row on top."""
    n = len(rows)
    ys = []
    for i, r in enumerate(rows):
        y = n - i
        ys.append(y)
        if r is None:
            continue
        if r[1] is None:                                   # family header, written inside the axes at the left edge
            ax.text(0.004, y, r[0], transform=ax.get_yaxis_transform(), fontsize=9, fontweight="bold", color=INK2,
                    va="center", ha="left")
            continue
        _, color, st = r
        b = box_stats(st, step)
        ax.bxp([b], positions=[y], vert=False, widths=0.62, showmeans=True, showcaps=True, shownotches=False,
               patch_artist=True, manage_ticks=False,
               boxprops=dict(facecolor=color, alpha=0.55, edgecolor=color, lw=1.2),
               medianprops=dict(color=INK, lw=2),
               whiskerprops=dict(color=color, lw=1.2), capprops=dict(color=color, lw=1.2),
               meanprops=dict(marker="D", markerfacecolor=INK, markeredgecolor=SURFACE, markersize=5))
        mx = st.loc[step, "max_cm"]
        ax.plot([mx], [y], ls="none", marker="x", color=INK2, ms=6, mew=1.5)
    real = [(y, r) for y, r in zip(ys, rows) if r is not None and r[1] is not None]
    ax.set_yticks([y for y, _ in real], [r[0] for _, r in real], fontsize=label_fontsize)
    ax.set_xscale("log")
    if xmax:
        ax.set_xlim(right=xmax)
    # readable numbers on the log axis: 1, 2, 5, 10, 20, 50, ... (no crowded minor labels)
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=20))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="x", which="major", color="#e1e0d9", lw=0.6)
    ax.set_ylim(0.3, n + 0.8)
    ax.grid(axis="y", visible=False)


def legend_handles():
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    return [Patch(facecolor=GREY, alpha=0.55, edgecolor=GREY, label="pudełko: 25.–75. percentyl (środkowe 50 %)"),
            Line2D([0], [0], color=INK, lw=2, label="mediana"),
            Line2D([0], [0], color=GREY, lw=1.2, label="wąs: do 95. percentyla"),
            Line2D([0], [0], ls="none", marker="D", color=INK, ms=5, label="średnia"),
            Line2D([0], [0], ls="none", marker="x", color=INK2, ms=6, mew=1.5, label="maksimum")]


def plot_all(fams, step):
    rows = []
    for fam, models in fams:
        rows.append((fam, None, None))
        rows += [(f"{n}, {v}" if v else n, c, st) for n, v, c, st in models]
    h = step / 100
    H = 0.26 * len(rows) + 2.6
    fig, ax = _fig(figsize=(12.5, H))
    vals = np.concatenate([r[2].loc[step, ["p95_cm", "max_cm"]].to_numpy() for r in rows if r[2] is not None])
    xmax = float(np.sort(vals)[int(0.9 * len(vals))]) * 2.0           # diverging models stay off the axis
    draw_boxes(ax, rows, step, xmax=xmax, label_fontsize=8)
    n = len(rows)
    for i, r in enumerate(rows):
        if r[2] is not None and r[2].loc[step, "p25_cm"] > xmax:
            ax.text(xmax * 0.97, n - i, "rozbieżny, poza osią  →", ha="right", va="center", fontsize=8, color=INK2)
    ax.set_xlabel("błąd położenia [cm] (skala logarytmiczna, im mniej tym lepiej)", color=INK2)
    fig.suptitle(f"Rozkład błędu predykcji na horyzoncie {h:g} s, wszystkie modele (20 trajektorii testowych)",
                 color=INK, x=0.01, ha="left", fontsize=11)
    _style(ax)
    ax.grid(axis="y", visible=False)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.30, right=0.985, top=1 - 0.6 / H, bottom=1.5 / H)
    fig.savefig(OUT / f"boxplots_{h:g}s.png", dpi=120, facecolor=SURFACE)
    plt.close(fig)


def plot_selected():
    sel = [(n, c, load_stats("one", p)) for n, p, c in SELECTED]
    fig, axes = _fig(1, len(BOX_STEPS), figsize=(18, 4.6), sharey=True)
    for ax, step in zip(axes, BOX_STEPS):
        vals = np.concatenate([st.loc[step, ["p95_cm", "max_cm"]].to_numpy() for _, _, st in sel])
        xmax = float(np.sort(vals)[int(0.85 * len(vals))]) * 2.0
        draw_boxes(ax, sel, step, xmax=xmax, label_fontsize=10)
        for i, (_, _, st) in enumerate(sel):
            if st.loc[step, "p25_cm"] > xmax:
                ax.text(xmax * 0.97, len(sel) - i, "rozbieżna →", ha="right", va="center", fontsize=8, color=INK2)
        ax.set_title(f"horyzont {step / 100:g} s", color=INK, loc="left", fontsize=11)
        ax.set_xlabel("błąd [cm] (log)", color=INK2)
        _style(ax)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Rozkład błędu modeli ostatecznego benchmarku (20 trajektorii testowych)", color=INK, x=0.01,
                 ha="left", fontsize=12)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(OUT / "boxplots_selected.png", dpi=120, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    compute_missing(args.jobs)
    fams = collect()
    write_md(fams)
    for step in BOX_STEPS:
        plot_all(fams, step)
    plot_selected()
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
