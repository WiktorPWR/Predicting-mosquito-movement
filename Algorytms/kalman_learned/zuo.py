"""Free-flight model of Zuo et al. (2026) learned from the data, and its use in a Kalman filter.

Model (Langevin, stimuli left out):  dr/dt = v,  dv/dt = alpha(s) v + xi,  s = |v|,  <xi xi^T> = Delta I delta.
The force acts along the flight direction and changes only the speed; turns come from the noise alone.

Learning (sparse Bayesian regression, Materials and Methods of the paper):
  * samples: central finite differences over HALF = 5 frames (tau = 0.05 s) on measured frames,
        v_k = (r_{k+5} - r_{k-5}) / (2 tau),  a_k = (r_{k+5} - 2 r_k + r_{k-5}) / tau^2,
    every 2*HALF frames so that neighbouring samples do not share positions; differencing over 0.05 s instead of
    10 ms keeps the measurement noise of the depth axis out of the acceleration.
  * basis: theta_m(v) = phi_m(s) v with phi_m(s) = L_m(s / S0) exp(-s / (2 S0)), Laguerre polynomials
    m = 0 .. M - 1, S0 = 0.5 m/s (the exact basis of the paper is in its Supplementary Materials, not available
    here; this is the substitute named in the paper). alpha(s) = sum_m w_m phi_m(s).
  * regression a = Theta w + e (3 equations per sample), prior w_m ~ N(0, gamma_m), EM for gamma and the noise
    variance sigma^2; sequential thresholding (drop the smallest |w|, refit) and choice by BIC.
  * Delta from the regression noise: for integrated white noise the second difference over tau has
    Var(a_k) = 2/3 Delta / tau, so Delta = 1.5 tau sigma^2.
  * two flight modes: the full model is fitted to every training trajectory of at least MIN_TRAJ_S, the
    trajectories are clustered (k-means, k = 2) on the two coefficients with the largest median |w| (robustly
    scaled: (w - median) / IQR, clipped to +-3), and one
    sparse model is fitted per cluster: "active" (larger |alpha|) and "idle" (alpha ~ 0).

Predictors (benchmark interface, positions in cm outside, m inside):
  * ZuoFilter with one mode: EKF with the force (state [r, v], measurement r, R from the learned CV filter,
    interpolated frames with variance core.INTERP_VAR as in the linear filters),
    forecast by integrating dr = v dt, dv = alpha(s) v dt from the filtered state;
  * ZuoFilter with two modes: IMM of CV (alpha = 0, Delta_idle) and the EKF (alpha_active, Delta_active),
    sticky Pi = [[0.995, 0.005], [0.005, 0.995]], forecast = mode-probability-weighted mean of the mode forecasts;
  * ZuoMC: Monte Carlo of the model alone (no filter): velocity from the last 0.05 s of positions, N_SIMS
    Euler-Maruyama paths, the forecast is their mean.
"""
import numpy as np

from Algorytms.kalman_learned import core

S0 = 0.5            # m/s, scale of the Laguerre basis
M = 6               # number of basis functions
HALF = 5            # finite-difference half width [frames]
MIN_TRAJ_S = 5.0    # trajectories used for the per-trajectory fits
CLIP = 3.0          # clustering features: (w - median) / IQR, clipped to +-CLIP
STICKY = 0.995
N_SIMS = 100
CM = 0.01


# --------------------------------------------------------------------------------------------------- basis
def phi(s, m=M):
    """phi_m(s) for m = 0..m-1, shape (len(s), m), and its derivative d phi / ds."""
    s = np.asarray(s, float)
    x = s / S0
    L = [np.ones_like(x), 1 - x]
    dL = [np.zeros_like(x), -np.ones_like(x)]
    for k in range(1, m - 1):
        L.append(((2 * k + 1 - x) * L[k] - k * L[k - 1]) / (k + 1))
        dL.append(((2 * k + 1 - x) * dL[k] - L[k] - k * dL[k - 1]) / (k + 1))
    L, dL = np.stack(L[:m], -1), np.stack(dL[:m], -1)
    e = np.exp(-x / 2)[..., None]
    return L * e, (dL - L / 2) * e / S0


class Alpha:
    """alpha(s) = sum over the kept basis functions of w_m phi_m(s)."""

    def __init__(self, w, idx):
        self.w, self.idx = np.asarray(w, float), np.asarray(idx, int)

    def __call__(self, s):
        return phi(s)[0][..., self.idx] @ self.w

    def deriv(self, s):
        return phi(s)[1][..., self.idx] @ self.w

    def to_dict(self):
        return dict(w=self.w.tolist(), basis=self.idx.tolist())


# ------------------------------------------------------------------------------------------------- samples
def samples(seqs, half=HALF):
    """Per trajectory: (v (k, 3) m/s, a (k, 3) m/s^2) from central differences, every 2*half frames."""
    tau = half * core.DT
    out = []
    for p, m in seqs:
        r = p * CM
        k = np.arange(half, len(r) - half, 2 * half)
        k = k[m[k - half] & m[k] & m[k + half]]
        v = (r[k + half] - r[k - half]) / (2 * tau)
        a = (r[k + half] - 2 * r[k] + r[k - half]) / tau ** 2
        out.append((v, a))
    return out


def normal_eq(v, a):
    """Theta^T Theta, Theta^T a, a^T a and the number of equations for the full basis."""
    th = phi(np.linalg.norm(v, axis=1))[0][:, None, :] * v[:, :, None]          # (k, 3, M)
    th = th.reshape(-1, M)
    y = a.reshape(-1)
    return th.T @ th, th.T @ y, float(y @ y), len(y)


# ---------------------------------------------------------------------------------------- sparse Bayes + EM
def sbl(G, b, yy, N, max_iter=500, tol=1e-8):
    """EM for the prior variances gamma and the noise variance sigma^2 (Tipping 2001). Returns mu, Sigma, sigma^2."""
    m = len(b)
    gamma, s2 = np.ones(m), max(yy / N, 1e-12)
    for _ in range(max_iter):
        Sig = np.linalg.inv(G / s2 + np.diag(1.0 / gamma))
        mu = Sig @ b / s2
        rss = yy - 2 * mu @ b + mu @ G @ mu
        s2_new = (rss + s2 * np.sum(1 - np.diag(Sig) / gamma)) / N
        gamma = np.maximum(mu ** 2 + np.diag(Sig), 1e-12)
        done = abs(s2_new - s2) < tol * s2
        s2 = s2_new
        if done:
            break
    return mu, Sig, s2


def fit_sparse(G, b, yy, N):
    """Sequential thresholding with EM refits; returns the model with the lowest BIC and the whole path."""
    idx = list(range(len(b)))
    path = []
    while idx:
        mu, _, s2 = sbl(G[np.ix_(idx, idx)], b[idx], yy, N)
        Gi = G[np.ix_(idx, idx)]
        rss = yy - 2 * mu @ b[idx] + mu @ Gi @ mu
        bic = N * np.log(rss / N) + len(idx) * np.log(N)
        path.append(dict(basis=list(idx), w=mu.tolist(), sigma2=float(s2), rss=float(rss), bic=float(bic)))
        idx = [i for j, i in enumerate(idx) if j != int(np.argmin(np.abs(mu)))]
    best = min(path, key=lambda d: d["bic"])
    return best, path


def kmeans2(X, rng, n_init=20, iters=100):
    best = None
    for _ in range(n_init):
        c = X[rng.choice(len(X), 2, replace=False)]
        for _ in range(iters):
            lab = np.argmin(((X[:, None] - c[None]) ** 2).sum(2), 1)
            new = np.array([X[lab == j].mean(0) if np.any(lab == j) else c[j] for j in range(2)])
            if np.allclose(new, c):
                break
            c = new
        inertia = ((X - c[lab]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, lab, c)
    return best[1]


def learn(train_seqs, seed=0, log=print):
    """Fit the pooled model and the two-mode models. Returns a dict with alpha / Delta per model and diagnostics."""
    tau = HALF * core.DT
    smp = samples(train_seqs)
    eqs = [normal_eq(v, a) for v, a in smp]
    tot = [sum(e[k] for e in eqs) for k in range(4)]
    res = {}
    best, path = fit_sparse(*tot)
    res["all"] = dict(best, delta=1.5 * tau * best["sigma2"], n_eq=tot[3], path=path)
    log(f"    Zuo all: basis {best['basis']}  Delta {res['all']['delta']:.4f} m^2/s^3  ({tot[3]} equations)")
    # per-trajectory full fits -> clustering
    long = [i for i, (p, _) in enumerate(train_seqs) if len(p) * core.DT >= MIN_TRAJ_S and eqs[i][3] >= 3 * 2 * M]
    W = np.array([sbl(*eqs[i])[0] for i in long])
    top = np.argsort(-np.median(np.abs(W), 0))[:2]
    X = W[:, top]
    # robust scaling: per-trajectory fits of short flights give a few extreme coefficients, which would otherwise
    # form a cluster of their own
    med, iqr = np.median(X, 0), np.subtract(*np.percentile(X, [75, 25], 0))
    X = np.clip((X - med) / iqr, -CLIP, CLIP)
    lab = kmeans2(X, np.random.default_rng(seed))
    grid = np.linspace(0.05, 1.2, 100)
    clusters = []
    for j in range(2):
        members = [long[k] for k in np.flatnonzero(lab == j)]
        t = [sum(eqs[i][k] for i in members) for k in range(4)]
        bj, pj = fit_sparse(*t)
        a = Alpha(bj["w"], bj["basis"])
        clusters.append(dict(bj, delta=1.5 * tau * bj["sigma2"], n_traj=len(members), n_eq=t[3], path=pj,
                             mean_abs_alpha=float(np.mean(np.abs(a(grid)))), members=[int(i) for i in members]))
    act = int(np.argmax([c["mean_abs_alpha"] for c in clusters]))
    res["active"], res["idle"] = clusters[act], clusters[1 - act]
    res["clustering"] = dict(coefficients=[int(i) for i in top], n_traj=len(long))
    for k in ("active", "idle"):
        c = res[k]
        log(f"    Zuo {k}: {c['n_traj']} trajectories, basis {c['basis']}, mean |alpha| {c['mean_abs_alpha']:.3f} 1/s, "
            f"Delta {c['delta']:.4f} m^2/s^3")
    return res


# ------------------------------------------------------------------------------------------------- filters
def _drift(alpha, v):
    """alpha(|v|) v and its Jacobian, for one state v (3,)."""
    s = np.linalg.norm(v)
    if alpha is None:
        return np.zeros(3), np.zeros((3, 3))
    a = float(alpha(np.array([s]))[0])
    J = a * np.eye(3)
    if s > 1e-6:
        J += float(alpha.deriv(np.array([s]))[0]) * np.outer(v, v) / s
    return a * v, J


def _propagate(alpha, r, v, max_h, dt=core.DT):
    """Deterministic integration for many states at once: r, v (k, 3) -> positions (k, max_h, 3)."""
    out = np.empty((len(r), max_h, 3))
    r, v = r.copy(), v.copy()
    for h in range(max_h):
        r = r + v * dt
        if alpha is not None:
            v = v + alpha(np.linalg.norm(v, axis=1))[:, None] * v * dt
        out[:, h] = r
    return out


class ZuoFilter:
    """EKF (one mode) or IMM of EKFs (several modes) with the Zuo force. modes: [(Alpha or None, Delta)]."""

    def __init__(self, modes, r_cm2, name, label, Pi=None, extra_params=None):
        self.modes = modes
        self.M = len(modes)
        self.Pi = np.eye(1) if Pi is None else np.asarray(Pi, float)
        self.R = np.diag(np.asarray(r_cm2, float) * CM ** 2)
        self.R_interp = np.eye(3) * core.INTERP_VAR * CM ** 2
        dt = core.DT
        I3 = np.eye(3)
        Qc = np.block([[dt ** 3 / 3 * I3, dt ** 2 / 2 * I3], [dt ** 2 / 2 * I3, dt * I3]])
        self.Q = [d * Qc for _, d in modes]
        self.name, self.label = name, label
        self.params = dict(modes=[dict(alpha=None if a is None else a.to_dict(), delta=float(d)) for a, d in modes],
                           Pi=self.Pi.tolist(), r_cm2=list(np.asarray(r_cm2, float)), **(extra_params or {}))

    def run(self, pos_m, measured):
        """Mode-conditioned filtered states (T, M, 6) and mode probabilities (T, M)."""
        dt, M = core.DT, self.M
        T = len(pos_m)
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        x = np.zeros((M, 6))
        x[:, :3] = pos_m[0]
        P = np.repeat(np.diag(np.r_[np.diag(self.R), np.full(3, (core.V0_STD * CM) ** 2)])[None], M, 0)
        mu = np.full(M, 1.0 / M)
        X, MU = np.empty((T, M, 6)), np.empty((T, M))
        X[0], MU[0] = x, mu
        for t in range(1, T):
            if M > 1:
                c = mu @ self.Pi
                w = mu[:, None] * self.Pi / c[None, :]
                xm = w.T @ x
                Pm = np.empty_like(P)
                for j in range(M):
                    d = x - xm[j]
                    Pm[j] = np.einsum("i,ikl->kl", w[:, j], P + d[:, :, None] * d[:, None, :])
                x, P = xm, Pm
            else:
                c = np.ones(1)
            ll = np.zeros(M)
            for j, (alpha, _) in enumerate(self.modes):
                f, J = _drift(alpha, x[j, 3:])
                Fj = np.eye(6)
                Fj[:3, 3:] = dt * np.eye(3)
                Fj[3:, 3:] += dt * J
                x[j] = np.r_[x[j, :3] + x[j, 3:] * dt, x[j, 3:] + f * dt]
                P[j] = Fj @ P[j] @ Fj.T + self.Q[j]
                S = P[j][:3, :3] + (self.R if measured[t] else self.R_interp)
                nu = pos_m[t] - x[j, :3]
                K = np.linalg.solve(S, P[j][:3, :]).T
                x[j] = x[j] + K @ nu
                P[j] = P[j] - K @ H @ P[j]
                P[j] = 0.5 * (P[j] + P[j].T)
                if measured[t]:
                    ll[j] = -0.5 * (np.linalg.slogdet(2 * np.pi * S)[1] + nu @ np.linalg.solve(S, nu))
            if M > 1:
                if measured[t]:
                    lw = np.log(c) + ll
                    p = np.exp(lw - lw.max())
                    mu = p / p.sum()
                else:
                    mu = c
                mu = np.clip(mu, 1e-12, None)
                mu /= mu.sum()
            X[t], MU[t] = x, mu
        return X, MU

    def forecast(self, pos, measured, origins, max_h):
        X, MU = self.run(pos * CM, np.asarray(measured, bool))
        out = np.zeros((len(origins), max_h, 3))
        for j, (alpha, _) in enumerate(self.modes):
            s = X[origins, j]
            out += MU[origins, j][:, None, None] * _propagate(alpha, s[:, :3], s[:, 3:], max_h)
        return (out / CM).astype(np.float32)


class ZuoMC:
    """Monte Carlo of the model alone: start at the last position with the velocity of the last 0.05 s."""

    def __init__(self, alpha, delta, name, label, n_sims=N_SIMS, seed=0, chunk=400):
        self.alpha, self.delta, self.n_sims, self.seed, self.chunk = alpha, float(delta), n_sims, seed, chunk
        self.name, self.label = name, label
        self.params = dict(alpha=alpha.to_dict(), delta=self.delta, n_sims=n_sims, seed=seed, velocity_from_s=HALF * core.DT)

    def forecast(self, pos, measured, origins, max_h):
        rng = np.random.default_rng(self.seed)
        dt = core.DT
        r = pos * CM
        o = np.asarray(origins)
        v0 = (r[o] - r[np.maximum(o - HALF, 0)]) / (HALF * dt)
        out = np.empty((len(o), max_h, 3), np.float32)
        sd = np.sqrt(self.delta * dt)
        for a in range(0, len(o), self.chunk):
            rr = np.repeat(r[o[a:a + self.chunk]][:, None], self.n_sims, 1)
            vv = np.repeat(v0[a:a + self.chunk][:, None], self.n_sims, 1)
            for h in range(max_h):
                s = np.linalg.norm(vv, axis=2)
                vv = vv + self.alpha(s)[..., None] * vv * dt + sd * rng.standard_normal(vv.shape)
                rr = rr + vv * dt
                out[a:a + self.chunk, h] = rr.mean(1) / CM
        return out
