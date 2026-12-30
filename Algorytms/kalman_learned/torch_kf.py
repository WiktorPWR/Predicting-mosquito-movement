"""Method A: the Kalman filter written in PyTorch and trained like a network, by gradient of the prediction error.

Parameters: log q (3,) and log r (3,), one per axis (log keeps them positive). Loss: mean Euclidean error of the
position predicted 0.1 s (10 steps) ahead, the same quantity as the validation objective (core.objective).
Training samples: random windows of WINDOW frames from the training trajectories; the filter starts at the window
start exactly as on a whole trajectory (position measured, velocity 0 with std V0_STD) and the loss is taken after
BURN_IN frames, i.e. on origins with >= 1 s of history, as in the benchmark. Adam, early stopping on the
validation objective (numpy filter on whole validation trajectories).
"""
import numpy as np
import torch

from Algorytms.kalman_learned import core

WINDOW = 140          # frames per training window: 100 burn-in + 30 origins + 10 target frames
BURN_IN = core.MIN_HISTORY - 1
BATCH = 256
LR = 0.05
STEPS_PER_EVAL = 25
MAX_EVALS = 40
PATIENCE = 4


def windows(seqs, rng, k):
    """k random windows (pos (k, WINDOW, 3), obs (k, WINDOW)) lying inside one trajectory."""
    long = [s for s in seqs if len(s[0]) >= WINDOW]
    w = np.array([len(p) - WINDOW + 1 for p, _ in long], float)
    pick = rng.choice(len(long), k, p=w / w.sum())
    pos, obs = np.empty((k, WINDOW, 3)), np.empty((k, WINDOW), bool)
    for j, i in enumerate(pick):
        p, m = long[i]
        a = rng.integers(0, len(p) - WINDOW + 1)
        pos[j], obs[j] = p[a:a + WINDOW], m[a:a + WINDOW]
        obs[j, 0] = True
    return torch.from_numpy(pos), torch.from_numpy(obs)


def loss_fn(log_q, log_r, pos, obs, h=core.H_OBJ):
    q, r = torch.exp(log_q), torch.exp(log_r)                     # (3,)
    dt = core.DT
    F = torch.tensor(core.transition(2), dtype=torch.float64)
    Q = q[:, None, None] * torch.tensor(core.noise_shape(2), dtype=torch.float64)
    B, T, _ = pos.shape
    x = torch.zeros(B, 3, 2, dtype=torch.float64)
    x = torch.cat([pos[:, 0, :, None], torch.zeros(B, 3, 1, dtype=torch.float64)], 2)
    P = torch.zeros(B, 3, 2, 2, dtype=torch.float64)
    P = P + torch.diag_embed(torch.stack([r, torch.full_like(r, core.V0_STD ** 2)], 1))
    errs, masks = [], []
    for t in range(1, T - h):
        x = x @ F.T
        P = F @ P @ F.T + Q
        S = P[..., 0, 0] + torch.where(obs[:, t, None], r, torch.full_like(r, core.INTERP_VAR))
        nu = pos[:, t] - x[..., 0]
        K = P[..., :, 0] / S[..., None]
        x = x + K * nu[..., None]
        P = P - K[..., :, None] * P[..., None, 0, :]
        if t >= BURN_IN:
            pred = x[..., 0] + x[..., 1] * (h * dt)
            errs.append(torch.linalg.norm(pred - pos[:, t + h], dim=-1))
            masks.append(obs[:, t] & obs[:, t + h])
    e, m = torch.stack(errs, 1), torch.stack(masks, 1)
    return (e * m).sum() / m.sum()


def train(train_seqs, val_batches, q0, r0, seed=0, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    log_q = torch.tensor(np.log(q0), dtype=torch.float64, requires_grad=True)
    log_r = torch.tensor(np.log(r0), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([log_q, log_r], lr=LR)
    best = (core.objective(val_batches, "cv", q0, r0), np.array(q0, float), np.array(r0, float))
    hist = [dict(step=0, train_loss=None, val_cm=best[0], q=list(best[1]), r=list(best[2]))]
    log(f"    A: start val {best[0]:.4f} cm")
    bad, step = 0, 0
    for ev in range(1, MAX_EVALS + 1):
        tl = []
        for _ in range(STEPS_PER_EVAL):
            pos, obs = windows(train_seqs, rng, BATCH)
            loss = loss_fn(log_q, log_r, pos, obs)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl.append(loss.item())
            step += 1
        q, r = np.exp(log_q.detach().numpy()), np.exp(log_r.detach().numpy())
        v = core.objective(val_batches, "cv", q, r)
        hist.append(dict(step=step, train_loss=float(np.mean(tl)), val_cm=v, q=q.tolist(), r=r.tolist()))
        log(f"    A: step {step:4d}  train {np.mean(tl):.4f}  val {v:.4f} cm  q {np.array2string(q, precision=0)}  "
            f"r {np.array2string(r, precision=5)}")
        if v < best[0] - 1e-5:
            best, bad = (v, q, r), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    return best[1], best[2], hist
