"""Figure: CPU call time of GRU and LSTM with the oneDNN backend on and off (from bench_cpu --scan).

Left: every study variant (window 20 / 50 / 100), oneDNN on vs off. Right: GRU and LSTM (input 3, hidden 32)
for windows of 1 ... 200 frames. Colour = oneDNN on / off, marker = cell (GRU square, LSTM circle).

Usage (from the repo root):
    python -m Algorytms.lstm.bench_cpu --scan --save Results/lstm/timing_onednn_laptop.json
    python -m Algorytms.lstm.plot_timing
"""
import json

import numpy as np

from Algorytms.common.data import RESULTS_DIR
from Algorytms.common.plots import INK, INK2, SERIES, _fig, _style, points

SRC = RESULTS_DIR / "lstm" / "timing_onednn_laptop.json"
OUT = RESULTS_DIR / "lstm" / "timing_onednn.png"
ON, OFF = SERIES[0], SERIES[1]
SHORT = {"gru_base": "GRU\nbazowa", "lstm_a": "LSTM A\n(H32)", "lstm_a28": "LSTM A'\n(H28)",
         "lstm_b": "LSTM B\n(wej. 6)", "gru_b": "GRU-B\n(wej. 6)", "lstm_c50": "LSTM C\n(okno 50)",
         "lstm_c100": "LSTM C\n(okno 100)"}


def main():
    res = json.loads(SRC.read_text(encoding="utf-8"))
    rows = res["variants"]
    fig, (a, b) = _fig(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.15, 1]))

    # left: variants, grouped bars on / off
    names = list(rows)
    x = np.arange(len(names))
    w = 0.38
    for k, (key, col, lab) in enumerate((("call_ms", ON, "oneDNN włączony (domyślnie)"),
                                         ("call_ms_no_onednn", OFF, "oneDNN wyłączony"))):
        v = [rows[n][key] for n in names]
        bars = a.bar(x + (k - 0.5) * w, v, w * 0.92, color=col, label=lab, zorder=3)
        for r, val in zip(bars, v):
            a.text(r.get_x() + r.get_width() / 2, val + 0.04, f"{val:.2f}", ha="center", va="bottom",
                   fontsize=7.5, color=INK2)
    labels = [SHORT.get(n, n) for n in names]
    a.set_xticks(x, labels, fontsize=8)
    a.set_ylabel("czas jednego wywołania [ms]", color=INK2)
    a.set_title("Warianty badania (batch 1, 1 wątek)", color=INK, loc="left", fontsize=11)
    a.legend(frameon=False, fontsize=9, loc="upper left")

    # right: window scan
    s = res["window_scan"]
    win = s["windows"]
    for key, col, m, hollow, lab in (("gru", ON, "s", False, "GRU, oneDNN włączony"),
                                     ("gru_no_onednn", OFF, "s", True, "GRU, oneDNN wyłączony"),
                                     ("lstm", ON, "o", False, "LSTM, oneDNN włączony"),
                                     ("lstm_no_onednn", OFF, "o", True, "LSTM, oneDNN wyłączony")):
        points(b, win, s[key], col, marker=m, hollow=hollow, label=lab, ms=7, zorder=3)
    b.set_xlabel("długość okna wejściowego [klatki po 10 ms]", color=INK2)
    b.set_ylabel("czas jednego wywołania [ms]", color=INK2)
    b.set_title("Czas a długość okna (wejście 3, hidden 32)", color=INK, loc="left", fontsize=11)
    b.annotate("LSTM z oneDNN: cała sekwencja\njednym kernelem, ~1,5 µs na krok", xy=(200, s["lstm"][-1]),
               xytext=(95, 2.2), fontsize=8.5, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    b.annotate("GRU i LSTM bez oneDNN: krok po kroku,\n~35 µs na krok", xy=(200, s["gru"][-1]), xytext=(105, 5.3), fontsize=8.5,
               color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    b.legend(frameon=False, fontsize=9, loc="upper left")

    for ax in (a, b):
        _style(ax)
        ax.set_ylim(bottom=0)
    fig.suptitle(f"Czas wywołania sieci na CPU: kernel oneDNN dla LSTM ({res['machine'].split()[0]}, "
                 f"PyTorch {res['torch'].split('+')[0]})", color=INK, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
