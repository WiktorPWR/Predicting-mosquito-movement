# Running the studies on the server

Three studies have a ready server bundle and start script:

| study | pack (on this computer) | start (on the server) | results to bring back |
|---|---|---|---|
| LSTM vs GRU | `python -m server.make_bundle lstm` | `bash server/run_lstm_study.sh` | `lstm_results.tar.gz` |
| Transformer | `python -m server.make_bundle transformer` | `bash server/run_transformer_study.sh` | `transformer_results.tar.gz` |
| Depth (2 / 3 layers) | `python -m server.make_bundle depth` | `bash server/run_depth_study.sh` | `depth_results.tar.gz` |

## Depth study (2 / 3 stacked layers), quick version

On this computer:

```
.venv/Scripts/python -m server.make_bundle depth
scp depth_server_bundle.zip sandbox:~
```

On the server:

```
ssh sandbox
mkdir -p ~/depth_study && cd ~/depth_study && unzip -o ~/depth_server_bundle.zip
tmux new -s depth 'bash server/run_depth_study.sh 2>&1 | tee -a depth_study.log'
```

What the script does:

- trains 4 variants (GRU 2 and 3 layers, LSTM B 2 and 3 layers) × 5 seeds, 6 at a time, 1 thread each, `nice 19`;
- evaluates them and compares them with the 1-layer GRU baseline and LSTM B (their evaluations are in the bundle);
- packs `depth_results.tar.gz`.

Expected time: ~9 h (training step time grows almost linearly with the number of layers: laptop, batch 64,
1 thread: GRU 9.0 / 16.7 / 23.4 ms, LSTM B 3.7 / 7.2 / 9.8 ms for 1 / 2 / 3 layers; ~47 run-hours on the server
in total). Progress: `~/ml/bin/python -m Algorytms.depth.run_all status`.

Back on this computer, in the repository root:

```
scp sandbox:~/depth_study/depth_results.tar.gz .
tar xzf depth_results.tar.gz
```

---

## Transformer study, quick version

On this computer:

```
.venv/Scripts/python -m server.make_bundle transformer
scp transformer_server_bundle.zip sandbox:~
```

On the server:

```
ssh sandbox
mkdir -p ~/transformer_study && cd ~/transformer_study && unzip -o ~/transformer_server_bundle.zip
tmux new -s tf 'bash server/run_transformer_study.sh 2>&1 | tee -a transformer_study.log'
```

What the script does:

- trains 3 variants × 5 seeds, 6 at a time, 1 thread each, `nice 19`;
- evaluates them and compares them with the GRU baseline and LSTM B (their evaluations are in the bundle);
- packs `transformer_results.tar.gz`.

Expected time: ~3.5–4 h. Progress: `~/ml/bin/python -m Algorytms.transformer.run_all status`.

Back on this computer, in the repository root:

```
scp sandbox:~/transformer_study/transformer_results.tar.gz .
tar xzf transformer_results.tar.gz
```

Stopping and resuming work exactly as described below for the LSTM study.

---

## LSTM vs GRU study (detailed description)

Target: the "sandbox" server.

| item | value |
|---|---|
| CPU | Debian in an Incus container, i5-8500, 6 cores, no CUDA |
| RAM | 7.6 GB |
| Python | venv in `~/ml` |
| access | SSH, shared with others (hence low priority) |

Everything runs on the CPU.

## 1. On this computer: pack

```
.venv/Scripts/python -m server.make_bundle lstm
```

This creates `lstm_server_bundle.zip` in the repository root (~34 MB). The data are not in git, so a clone is not
enough; the zip contains:
- the code and `requirements.txt`;
- `Data/ML_dataset` and `Data/Benchmark`;
- the selected GRU, which is GRU baseline seed 0;
- the results already computed here.

## 2. On the server: unpack and start

```
scp lstm_server_bundle.zip sandbox:~
ssh sandbox
mkdir -p ~/lstm_study && cd ~/lstm_study && unzip -o ~/lstm_server_bundle.zip
tmux new -s lstm 'bash server/run_lstm_study.sh 2>&1 | tee -a lstm_study.log'
```

Detach with `Ctrl+B`, then `D`, and log out; the run continues. Come back later with `tmux attach -t lstm`.

[run_lstm_study.sh](run_lstm_study.sh) does everything in order:

1. **Packages:** `pip install -r requirements.txt` into `~/ml`; torch from the CPU-only index.
2. **Benchmark:** the training-step benchmark of the server, once, a few minutes →
   `Results/lstm/bench_train_<host>.md`.
3. **Training:** 34 runs (7 variants × 5 seeds, minus GRU baseline seed 0, which is reused).
   - 6 at a time, 1 thread each, slowest runs first.
   - Each run takes ~0.45 GB RAM.
   - The script lowers the number of parallel runs if less RAM is free, so it never falls into swap.
4. **Evaluation:** all models on the benchmark, 6 in parallel → `Results/lstm/results.md` + figures.
5. **Packing:** `lstm_results.tar.gz` with `Results/lstm`, without checkpoints.

Everything runs with `nice 19`. Why 1 thread per run rather than 1 run with 6 threads: with networks of a few
thousand parameters, extra threads make one step slower, not faster. The laptop benchmark shows it: GRU 9.6 ms
per step with 1 thread, 22.8 ms with 4.

**Expected time:** about 10–12 h. The benchmark in step 2 gives the exact per-epoch numbers for the server.

## Stopping and resuming

- **Stop:** `Ctrl+C` in tmux, or `tmux kill-session -t lstm`.
- **Resume:** start the same `tmux new ...` command again.
  - Finished runs are skipped.
  - Interrupted runs continue after their last finished epoch: a checkpoint is saved after every epoch.
  - Already evaluated models are not evaluated again.

## Progress

```
~/ml/bin/python -m Algorytms.lstm.run_all status      # every run: waiting / epoch k of 40 / done
tail -f lstm_study.log
tail Results/lstm/lstm_c100/seed0/train.log           # loss, validation error and time of every epoch
```

Partial table at any time, on the finished runs:
`OMP_NUM_THREADS=1 nice -n 19 ~/ml/bin/python -m Algorytms.lstm.run --jobs 1`.

## 3. Back on this computer

Copy `lstm_results.tar.gz` back and unpack it in the repository root:

```
scp sandbox:~/lstm_study/lstm_results.tar.gz .
tar xzf lstm_results.tar.gz
```

This fills `Results/lstm/`.

The Raspberry Pi time column is filled after running
`python -m Algorytms.lstm.bench_cpu --save Results/lstm/timing_raspberry.json` on the Pi, then
`python -m Algorytms.lstm.run` once more.
