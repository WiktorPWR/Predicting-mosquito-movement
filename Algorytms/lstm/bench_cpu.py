"""CPU time of one network call (batch 1, one 0.1 s block = 10 displacements) for every variant.

Weights do not change the time, so freshly initialised networks are used: this runs anywhere with numpy and
torch, e.g. on the Raspberry Pi (copy the repository, no data or trained models needed).

Every variant is timed twice:
  call_ms             as used everywhere (PyTorch defaults)
  call_ms_no_onednn   with the oneDNN (MKL-DNN) backend switched off
On x86 PyTorch runs nn.LSTM with one fused oneDNN kernel for the whole sequence, while nn.GRU has no such
kernel and runs every time step as a dozen small separate operations. At batch 1 and hidden 32 the overhead of
launching those operations dominates, so the LSTM is ~3x faster with oneDNN on and about as fast as the GRU
with it off. --scan also times both cells (input 3, hidden 32) for windows of 1 ... 200 frames: with oneDNN the
LSTM time hardly grows with the window, the GRU time grows linearly.

Usage (from the repo root):
    python -m Algorytms.lstm.bench_cpu [--scan]                                       # print
    python -m Algorytms.lstm.bench_cpu --scan --save Results/lstm/timing_onednn_laptop.json
    python -m Algorytms.lstm.bench_cpu --save Results/lstm/timing_raspberry.json      # on the Raspberry Pi
"""
import argparse
import json
import platform
import time

import numpy as np
import torch

from Algorytms.lstm.model import N_IN, VARIANTS, RNNNet, n_params, weights_bytes

SCAN_WINDOWS = (1, 10, 20, 50, 100, 200)


@torch.no_grad()
def call_ms(net, window, n_in, warmup=200, n=2000, onednn=True):
    """Median wall time [ms] of net(x) for x of shape (1, window, n_in), one CPU thread."""
    torch.set_num_threads(1)
    net.eval()
    x = torch.randn(1, window, n_in)
    with torch.backends.mkldnn.flags(enabled=onednn):
        for _ in range(warmup):
            net(x)
        t = np.empty(n)
        for i in range(n):
            t0 = time.perf_counter()
            net(x)
            t[i] = time.perf_counter() - t0
    return float(np.median(t) * 1000)


def bench(scan=False):
    rows = {}
    for name, v in VARIANTS.items():
        torch.manual_seed(0)
        net = RNNNet(v["cell"], N_IN[v["inp"]], v["hidden"])
        rows[name] = dict(params=n_params(net), weights_bytes=weights_bytes(net),
                          call_ms=call_ms(net, v["window"], N_IN[v["inp"]]),
                          call_ms_no_onednn=call_ms(net, v["window"], N_IN[v["inp"]], onednn=False))
    res = {"machine": f"{platform.node()} {platform.machine()} {platform.processor()}".strip(),
           "torch": torch.__version__, "onednn_available": torch.backends.mkldnn.is_available(), "variants": rows}
    if scan:
        res["window_scan"] = {"windows": list(SCAN_WINDOWS)}
        for cell in ("gru", "lstm"):
            torch.manual_seed(0)
            net = RNNNet(cell, 3, 32)
            for onednn in (True, False):
                key = cell + ("" if onednn else "_no_onednn")
                res["window_scan"][key] = [call_ms(net, w, 3, 100, 500, onednn) for w in SCAN_WINDOWS]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save")
    ap.add_argument("--scan", action="store_true", help="also time GRU and LSTM for windows of 1 ... 200 frames")
    args = ap.parse_args()
    res = bench(args.scan)
    print(res["machine"], "torch", res["torch"], "oneDNN available:", res["onednn_available"])
    print(f"{'variant':10s} {'param':>5s} {'weights':>8s} {'oneDNN on':>10s} {'oneDNN off':>11s}")
    for name, r in res["variants"].items():
        print(f"{name:10s} {r['params']:5d} {r['weights_bytes'] / 1024:5.1f} kB {r['call_ms']:7.3f} ms "
              f"{r['call_ms_no_onednn']:8.3f} ms")
    if args.scan:
        s = res["window_scan"]
        print("window      " + " ".join(f"{w:6d}" for w in s["windows"]))
        for key in ("gru", "lstm", "gru_no_onednn", "lstm_no_onednn"):
            print(f"{key:15s} " + " ".join(f"{t:6.3f}" for t in s[key]) + "  ms")
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
