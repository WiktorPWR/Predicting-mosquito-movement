"""IMM: two CV Kalman filters, one learned on straight flight and one on turns, mixed by the IMM algorithm.

Segmentation of the training data (labels use past AND future frames, so they exist only for learning):
  frame t is "straight" when the direction of the displacement p(t) - p(t - HALF) and of p(t + HALF) - p(t)
  differs by less than ANGLE_DEG, both displacements correspond to a speed of at least V_MIN_CM_S, and this holds
  for at least MIN_RUN consecutive frames; every other frame is a "turn". HALF = 5 frames, i.e. a window of
  +-0.05 s (0.1 s in total); MIN_RUN = 20 frames = 0.2 s.
Each mode is a per-axis CV filter (core.py) with its own q and r, learned by
  C) EM on the straight segments / on the turn segments (each segment a separate sequence), or
  B) grid search of q on validation, scoring only origins labelled straight / turn (r from EM on all data).
Mode transition matrix Pi: frequencies of label changes between consecutive frames of the training set.

IMM (Blom & Bar-Shalom 1988), per frame: mixing of the mode-conditioned states with Pi, prediction and update in
every mode, mode probabilities from the joint 3-axis Gaussian likelihood of the measurement. The forecast is the
extrapolation of the probability-weighted state (both modes are CV, so this equals the weighted mean of the two
mode forecasts).
"""
import numpy as np

from Algorytms.kalman_learned import core

ANGLE_DEG = 10.0
HALF = 5
MIN_RUN = 20
V_MIN_CM_S = 5.0


def runs(mask):
    """Start/end (exclusive) of the True runs of a boolean array."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def straight_labels(pos, angle_deg=ANGLE_DEG, half=HALF, min_run=MIN_RUN, v_min=V_MIN_CM_S):
    T = len(pos)
    lab = np.zeros(T, bool)
    if T <= 2 * half:
        return lab
    back = pos[half:T - half] - pos[:T - 2 * half]
    fwd = pos[2 * half:] - pos[half:T - half]
    nb, nf = np.linalg.norm(back, axis=1), np.linalg.norm(fwd, axis=1)
    dmin = v_min * half * core.DT
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (back * fwd).sum(1) / (nb * nf)
    lab[half:T - half] = (nb > dmin) & (nf > dmin) & (cos > np.cos(np.radians(angle_deg)))
    for a, b in zip(*runs(lab)):
        if b - a < min_run:
            lab[a:b] = False
    return lab


def segments(seqs, labels, want, min_len=10):
    """Contiguous pieces of the trajectories where labels == want (each a separate sequence for EM)."""
    out = []
    for (p, m), lab in zip(seqs, labels):
        for a, b in zip(*runs(lab == want)):
            if b - a >= min_len:
                mm = m[a:b].copy()
                mm[0] = True
                out.append((p[a:b], mm))
    return out


def transition_matrix(labels):
    """Pi[i, j] = P(mode j at t+1 | mode i at t), modes 0 = straight, 1 = turn."""
    C = np.zeros((2, 2))
    for lab in labels:
        m = (~lab).astype(int)
        np.add.at(C, (m[:-1], m[1:]), 1)
    return C / C.sum(1, keepdims=True)


def imm_run(batch, qs, rs, Pi):
    """IMM over a Batch with two per-axis CV modes. Returns the combined filtered state (B, T, 3, 2) and the mode
    probabilities (B, T, 2)."""
    n, M = 2, 2
    F, Qc = core.transition(n), core.noise_shape(n)
    qs, rs = np.asarray(qs, float), np.asarray(rs, float)                          # (M, 3)
    Q = qs[:, :, None, None] * Qc                                                  # (M, 3, n, n)
    B, T = batch.obs.shape
    x0, P0 = core.initial(batch, n, rs.mean(0))
    x = np.repeat(x0[:, None], M, 1)                                                # (B, M, 3, n)
    P = np.repeat(P0[:, None], M, 1)
    mu = np.full((B, M), 1.0 / M)
    xf, muf = np.empty((B, T, 3, n)), np.empty((B, T, M))
    xf[:, 0], muf[:, 0] = x0, mu
    for t in range(1, T):
        c = mu @ Pi                                                                 # (B, M)
        w = mu[:, :, None] * Pi[None] / c[:, None, :]                               # (B, i, j)
        xm = np.einsum("bij,bian->bjan", w, x)
        dx = x[:, :, None] - xm[:, None]                                            # (B, i, j, 3, n)
        Pm = np.einsum("bij,bijanm->bjanm", w, P[:, :, None] + dx[..., :, None] * dx[..., None, :])
        x = xm @ F.T
        P = F @ Pm @ F.T + Q
        o = batch.obs[:, t]
        S = P[..., 0, 0] + np.where(o[:, None, None], rs, core.INTERP_VAR)          # (B, M, 3)
        nu = batch.pos[:, t, None] - x[..., 0]
        K = P[..., :, 0] / S[..., None]
        om = batch.valid[:, t, None, None, None]
        x = np.where(om, x + K * nu[..., None], x)
        P = np.where(om[..., None], P - K[..., :, None] * P[..., None, 0, :], P)
        P = 0.5 * (P + np.swapaxes(P, -1, -2))
        ll = -0.5 * (np.log(2 * np.pi * S) + nu * nu / S).sum(2)                    # (B, M)
        lw = np.log(c) + ll
        lw -= lw.max(1, keepdims=True)
        post = np.exp(lw)
        post /= post.sum(1, keepdims=True)
        mu = np.where(o[:, None], post, c)
        mu = np.clip(mu, 1e-12, None)
        mu /= mu.sum(1, keepdims=True)
        xf[:, t] = np.einsum("bj,bjan->ban", mu, x)
        muf[:, t] = mu
    return xf, muf


def objective(batches, qs, rs, Pi, h=core.H_OBJ):
    s, k = 0.0, 0
    for b in batches:
        err = core.prediction_errors(b, imm_run(b, qs, rs, Pi)[0], "cv", h)
        ok = ~np.isnan(err)
        s += err[ok].sum()
        k += ok.sum()
    return s / max(k, 1)


class IMM:
    """Benchmark interface around the two-mode IMM."""

    def __init__(self, qs, rs, Pi, name, label, extra_params=None):
        self.qs, self.rs, self.Pi = np.asarray(qs, float), np.asarray(rs, float), np.asarray(Pi, float)
        self.name, self.label = name, label
        self.params = dict(q_straight=self.qs[0].tolist(), q_turn=self.qs[1].tolist(),
                           r_straight=self.rs[0].tolist(), r_turn=self.rs[1].tolist(), Pi=self.Pi.tolist(),
                           **(extra_params or {}))

    def forecast(self, pos, measured, origins, max_h):
        b = core.Batch([(pos.astype(np.float64), np.asarray(measured, bool))])
        xf = imm_run(b, self.qs, self.rs, self.Pi)[0][0]
        rows = core.horizon_rows(2, max_h)
        return np.einsum("oan,hn->oha", xf[origins], rows).astype(np.float32)
