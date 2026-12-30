"""Learned linear Kalman filters: CV and CA motion models, batched filter, RTS smoother, EM, prediction objective.

The three axes are independent (diagonal R, process noise per axis), so each trajectory runs three scalar-
measurement filters with state [p, v] (CV) or [p, v, a] (CA) per axis. Many trajectories are processed at once:
they are padded to a common length and stacked (Batch), and every array carries a (batch, axis) prefix.

Process noise: continuous white noise of the highest derivative, Q = q_axis * Qc
  CV: white-noise acceleration,  Qc = [[dt^3/3, dt^2/2], [dt^2/2, dt]]
  CA: white-noise jerk,          Qc = [[dt^5/20, dt^4/8, dt^3/6], [dt^4/8, dt^3/3, dt^2/2], [dt^3/6, dt^2/2, dt]]
Parameters: q (3,) [cm^2/s^3 for CV, cm^2/s^5 for CA] and r (3,) measurement variance [cm^2], one per axis.
Interpolated frames are measurements with the fixed variance INTERP_VAR (as in kalman/kalman_filter.py: the
gap-filling error); they never enter the likelihood or the M step for r.

Adaptive Q (optional, `adapt=(thr, beta)`): after every update the normalised innovation squared of the three
axes, NIS = sum(nu^2 / S) (chi^2 with 3 degrees of freedom), is compared with the threshold thr; while it is
above, the next prediction uses beta * Q (the filter trusts the model less right after a manoeuvre).

EM (Shumway & Stoffer 1982) with the structured Q: E step = Kalman filter + RTS smoother, M step
    r_a = mean over measured frames of (y - p_smoothed)^2 + Var(p_smoothed)
    q_a = mean over transitions of tr(Qc^-1 E[w w^T]) / n,   w = x_{t+1} - F x_t
Units: cm, s.
"""
import numpy as np

from Algorytms.common.data import FRAME_S
from Algorytms.common.ml_data import load_split

DT = FRAME_S
ORDER = {"cv": 2, "ca": 3}
MIN_HISTORY = 100        # as in common/evaluation.py: origins after 1 s of history
H_OBJ = 10               # objective horizon: 10 steps = 0.1 s
V0_STD = 50.0            # initial velocity std [cm/s] (direction unknown at the start)
A0_STD = 1000.0          # initial acceleration std [cm/s^2] (CA)
INTERP_VAR = 1.0          # cm^2, variance of an interpolated frame (kalman_filter.INTERP_STD_CM ** 2)
BUDGET = 250_000         # padded batch size x length per Batch (memory of the stored smoother arrays)


def transition(n, dt=DT):
    if n == 2:
        return np.array([[1.0, dt], [0.0, 1.0]])
    return np.array([[1.0, dt, dt * dt / 2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])


def noise_shape(n, dt=DT):
    if n == 2:
        return np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    return np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6], [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2],
                     [dt ** 3 / 6, dt ** 2 / 2, dt]])


def horizon_rows(n, max_h, dt=DT):
    """First row of F^h for h = 1..max_h: position after h steps from the state, (max_h, n)."""
    h = np.arange(1, max_h + 1) * dt
    rows = [np.ones_like(h), h] + ([h * h / 2] if n == 3 else [])
    return np.stack(rows, 1)


# ---------------------------------------------------------------------------------------------------- data
class Batch:
    """Trajectories padded to one length: pos (B, T, 3), obs (B, T) measured frames, valid (B, T) inside."""

    def __init__(self, seqs):
        lens = np.array([len(p) for p, _ in seqs])
        B, T = len(seqs), int(lens.max())
        self.lens = lens
        self.pos = np.zeros((B, T, 3))
        self.obs = np.zeros((B, T), bool)
        for i, (p, m) in enumerate(seqs):
            self.pos[i, :len(p)] = p
            self.pos[i, len(p):] = p[-1]
            self.obs[i, :len(p)] = m
        self.valid = np.arange(T)[None, :] < lens[:, None]
        self.extra = {}            # per-frame arrays aligned with pos (e.g. regime labels), set by callers


def make_batches(seqs, budget=BUDGET, extra=None):
    """Sort by length and group into Batches with (batch size x max length) <= budget.
    extra: {name: list of per-frame arrays aligned with seqs} copied into Batch.extra (padded with False/0)."""
    order = np.argsort([len(p) for p, _ in seqs])[::-1]
    groups, cur, cur_max = [], [], 0
    for i in order:
        L = len(seqs[i][0])
        if cur and max(cur_max, L) * (len(cur) + 1) > budget:
            groups.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, L)
    groups.append(cur)
    out = []
    for g in groups:
        b = Batch([seqs[i] for i in g])
        b.index = np.array(g)
        for k, arrs in (extra or {}).items():
            a = np.zeros(b.obs.shape, np.asarray(arrs[0]).dtype)
            for j, i in enumerate(g):
                a[j, :len(arrs[i])] = arrs[i]
            b.extra[k] = a
        out.append(b)
    return out


def split_seqs(name):
    """Trajectories of an ML_dataset split ('train', 'val', 'test') as [(pos (T, 3) cm, measured (T,))]."""
    s = load_split(name)
    o = s["offsets"]
    return [(s["pos"][a:b].astype(np.float64), s["measured"][a:b].astype(bool)) for a, b in zip(o[:-1], o[1:])]


# -------------------------------------------------------------------------------------------------- filter
def initial(batch, n, r):
    B = batch.pos.shape[0]
    x = np.zeros((B, 3, n))
    x[:, :, 0] = batch.pos[:, 0]
    P = np.zeros((B, 3, n, n))
    P[..., 0, 0] = r
    P[..., 1, 1] = V0_STD ** 2
    if n == 3:
        P[..., 2, 2] = A0_STD ** 2
    return x, P


def kf_run(batch, model, q, r, adapt=None, store=False):
    """Run the filter over a Batch. Returns dict: xf (B, T, 3, n) filtered states, loglik (sum over measured
    frames inside the trajectories); with store=True also xp, pp (predicted) and pf (filtered covariance)."""
    n = ORDER[model]
    F, Qc = transition(n), noise_shape(n)
    q, r = np.broadcast_to(np.asarray(q, float), (3,)), np.broadcast_to(np.asarray(r, float), (3,))
    Q = q[:, None, None] * Qc                                    # (3, n, n)
    B, T = batch.obs.shape
    x, P = initial(batch, n, r)
    xf = np.empty((B, T, 3, n))
    xf[:, 0] = x
    if store:
        xp, pp, pf = np.empty((B, T, 3, n)), np.empty((B, T, 3, n, n)), np.empty((B, T, 3, n, n))
        xp[:, 0], pp[:, 0], pf[:, 0] = x, P, P
    mult = np.ones(B)
    loglik = 0.0
    for t in range(1, T):
        x = x @ F.T
        P = F @ P @ F.T + (Q if adapt is None else mult[:, None, None, None] * Q)
        if store:
            xp[:, t], pp[:, t] = x, P
        o = batch.obs[:, t]
        S = P[..., 0, 0] + np.where(o[:, None], r, INTERP_VAR)  # (B, 3)
        nu = batch.pos[:, t] - x[..., 0]
        K = P[..., :, 0] / S[..., None]                          # (B, 3, n)
        om = batch.valid[:, t, None, None]
        x = np.where(om, x + K * nu[..., None], x)
        P = np.where(om[..., None], P - K[..., :, None] * P[..., None, 0, :], P)
        P = 0.5 * (P + np.swapaxes(P, -1, -2))
        if o.any():
            ll = -0.5 * (np.log(2 * np.pi * S) + nu * nu / S).sum(1)
            loglik += ll[o].sum()
        if adapt is not None:
            nis = (nu * nu / S).sum(1)
            mult = np.where(o, np.where(nis > adapt[0], adapt[1], 1.0), mult)
        xf[:, t] = x
        if store:
            pf[:, t] = P
    out = dict(xf=xf, loglik=loglik)
    if store:
        out.update(xp=xp, pp=pp, pf=pf)
    return out


def prediction_errors(batch, xf, model, h=H_OBJ, min_history=MIN_HISTORY):
    """Error [cm] of the position predicted h steps ahead from every frame, (B, T), NaN where not scored
    (same rule as common/evaluation.py: origin measured, >= min_history frames of history, target measured)."""
    n = ORDER[model]
    row = horizon_rows(n, h)[-1]
    pred = xf @ row                                              # (B, T, 3)
    B, T = batch.obs.shape
    err = np.full((B, T), np.nan)
    if T <= h:
        return err
    e = np.linalg.norm(pred[:, :T - h] - batch.pos[:, h:], axis=2)
    ok = batch.obs[:, :T - h] & batch.obs[:, h:] & batch.valid[:, h:]
    ok[:, :min_history - 1] = False
    err[:, :T - h] = np.where(ok, e, np.nan)
    return err


def objective(batches, model, q, r, adapt=None, h=H_OBJ, mask_key=None):
    """Mean error [cm] at horizon h over all scored origins of the batches (optionally only where
    batch.extra[mask_key] is True)."""
    s, k = 0.0, 0
    for b in batches:
        err = prediction_errors(b, kf_run(b, model, q, r, adapt)["xf"], model, h)
        if mask_key is not None:
            err = np.where(b.extra[mask_key], err, np.nan)
        ok = ~np.isnan(err)
        s += err[ok].sum()
        k += ok.sum()
    return s / max(k, 1)


# ------------------------------------------------------------------------------------------------------ EM
def smoother_stats(batch, model, q, r):
    """One E step on a Batch: filter + RTS smoother. Returns per-axis sums for the M step and the log-likelihood:
    (sum_q (3,), n_q (3,), sum_r (3,), n_r (3,), loglik)."""
    n = ORDER[model]
    F, Qc = transition(n), noise_shape(n)
    Qi = np.linalg.inv(Qc)
    run = kf_run(batch, model, q, r, store=True)
    xf, xp, pp, pf = run["xf"], run["xp"], run["pp"], run["pf"]
    B, T = batch.obs.shape
    xs, Ps = xf[:, T - 1].copy(), pf[:, T - 1].copy()
    sum_q, n_q, sum_r, n_r = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)

    def add_r(t, xs, Ps):
        o = batch.obs[:, t] & batch.valid[:, t]
        if o.any():
            res = batch.pos[o, t] - xs[o, :, 0]
            sum_r[:] += (res * res + Ps[o, :, 0, 0]).sum(0)
            n_r[:] += o.sum()

    add_r(T - 1, xs, Ps)
    for t in range(T - 2, -1, -1):
        J = np.swapaxes(np.linalg.solve(pp[:, t + 1], F @ pf[:, t]), -1, -2)     # Pf F^T Pp^-1
        xs_t = xf[:, t] + (J @ (xs - xp[:, t + 1])[..., None])[..., 0]
        Ps_t = pf[:, t] + J @ (Ps - pp[:, t + 1]) @ np.swapaxes(J, -1, -2)
        # transition t -> t+1, inside the trajectory
        v = batch.valid[:, t + 1]
        if v.any():
            d = xs[v] - xs_t[v] @ F.T                                            # (b, 3, n)
            C = Ps[v] @ np.swapaxes(J[v], -1, -2)                                 # Cov(x_{t+1}, x_t)
            Eww = (d[..., :, None] * d[..., None, :] + Ps[v] - C @ F.T - F @ np.swapaxes(C, -1, -2)
                   + F @ Ps_t[v] @ F.T)
            sum_q += np.einsum("ij,baji->a", Qi, Eww) / n
            n_q += v.sum()
        xs, Ps = xs_t, Ps_t
        add_r(t, xs, Ps)
    return sum_q, n_q, sum_r, n_r, run["loglik"]


def em(batches, model, q0, r0, max_iter=60, tol=1e-6, log=print):
    """EM for q (3,) and r (3,). Returns q, r and the history [(iteration, loglik, q, r)]."""
    q, r = np.array(q0, float), np.array(r0, float)
    hist, prev = [], None
    for it in range(1, max_iter + 1):
        tot = [np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), 0.0]
        for b in batches:
            for k, v in enumerate(smoother_stats(b, model, q, r)):
                tot[k] = tot[k] + v
        sq, nq, sr, nr, ll = tot
        hist.append(dict(iteration=it, loglik=float(ll), q=q.tolist(), r=r.tolist()))
        log(f"    EM {model} it {it:2d}: loglik {ll:.6e}  q {np.array2string(q, precision=1)}  "
            f"r {np.array2string(r, precision=6)}")
        q, r = sq / nq, sr / nr
        if prev is not None and abs(ll - prev) < tol * abs(prev):
            break
        prev = ll
    return q, r, hist


# ------------------------------------------------------------------------------------------------- forecast
class LinearKF:
    """Benchmark interface (common/evaluation.py) around a learned per-axis linear Kalman filter."""

    def __init__(self, model, q, r, name, label, adapt=None, extra_params=None):
        self.model, self.q, self.r, self.adapt = model, np.asarray(q, float), np.asarray(r, float), adapt
        self.name, self.label = name, label
        self.params = dict(model=model, q=self.q.tolist(), r=self.r.tolist(),
                           adapt=None if adapt is None else dict(threshold=adapt[0], boost=adapt[1]),
                           **(extra_params or {}))

    def forecast(self, pos, measured, origins, max_h):
        b = Batch([(pos.astype(np.float64), np.asarray(measured, bool))])
        xf = kf_run(b, self.model, self.q, self.r, self.adapt)["xf"][0]           # (T, 3, n)
        rows = horizon_rows(ORDER[self.model], max_h)
        return np.einsum("oan,hn->oha", xf[origins], rows).astype(np.float32)
