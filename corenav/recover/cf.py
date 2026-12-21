"""Counterfactual recovery: abduction, action do(A = empty), prediction
(paper Sec. IV-D, Eqs. abduction and prediction).

At an epoch with detected spoofed satellites S_A, given
  * the trusted filter's one-step prediction (x_bar_k, P_k), which has
    processed all observables up to k0 and only the trusted set T_k after it,
  * its posterior after the update with T_k (the abduction target of Prop. 1),
the module
  1. abduction: draws N_p particles of the state from the trusted posterior;
     for every particle the exogenous noise of the spoofed channels after k0 is
     drawn from its prior N(0, 1) (it cannot be recovered from the attacked
     observables), and the residuals are generated sequentially by the flow,
     whose context holds the pre-onset residuals and then the residuals
     generated at the preceding epochs (multipath correlation across the onset);
  2. action: do(A = empty) restores the attack-free mechanisms m^iota + g_theta
     for the satellites of S_A;
  3. prediction: regenerates their observables at every particle,
     y_cf = m(x^(i), xi^s) + g_theta(e^s, u^(i)), keeps the trusted observables
     as observed, and passes them to the update step of the unmodified filter
     Pi initialised at the trusted prediction.

Implementation notes (state them in the paper's setup section):
  * The EKF update is linearised at the prediction, so its gain K_k and the
    predicted measurement h(x_bar_k) are the same for every particle; each
    particle's output is x_bar_k + K_k (y^(i) - h). One update gives K_k and h,
    then all particles are mapped at the cost of one matrix product.
  * Particles are drawn from the Gaussian trusted posterior with equal weights
    (the linear-Gaussian approximation of Lemma 1). Re-weighting by the flow
    likelihoods of the trusted observables is available through `weight_fn`.
  * Counterfactual pseudorange and range rate are generated for S_A; no
    counterfactual carrier phase (TDCP) is generated.
  * Antithetic sampling (default): particles come in pairs +dx, -dx, and the
    exogenous noise of each pair is (u, -u). The particle mean then equals the
    trusted posterior mean exactly, and the Monte Carlo error of x_cf is that
    of the nonlinear terms only. Without it, the error of the sample mean is
    sqrt(P+/N_p) per state: under full capture P+ is the inertial covariance,
    which reaches hundreds of metres in the clock, and x_cf scattered by
    +-60 m (99th percentile) around the trusted posterior on TEXBAT
    (2026-12-20), which is noise and not information (Lemma 1).
"""
import numpy as np
import pandas as pd
import torch

from ..models import flows, physics
from ..nav.ekf import CB, CC, CD, R, V

KINDS_CF = ("rho", "rhodot")


class ResidualGenerator:
    """Sequential generator of attack-free residuals for the spoofed satellites,
    one history per particle and satellite (lags of the flow's context)."""

    def __init__(self, flow_set, env, n_p, rng, clip=6.0, antithetic=True):
        """flow_set: {kind: ConditionalFlow1D} (from detect.shift.FlowResidualModel.f)
        or None for the white Gaussian model given by `white_sigma`."""
        self.f = flow_set
        self.env, self.n_p, self.rng, self.clip = env, n_p, rng, clip
        self.antithetic = antithetic
        self.hist = {}                    # (kind, prn) -> (n_p, L) lags, newest first
        self.mask = {}                    # (kind, prn) -> (n_p, L)

    def reset(self):
        self.hist, self.mask = {}, {}

    def seed(self, kind, prn, lags):
        """Pre-onset residuals of (kind, prn), newest first (shared by all particles)."""
        f = self.f[kind]
        L = f.L
        h = np.zeros((self.n_p, L))
        m = np.zeros((self.n_p, L))
        k = min(L, len(lags))
        if k:
            h[:, :k] = np.asarray(lags[:k])[None, :]
            m[:, :k] = 1.0
        self.hist[(kind, prn)], self.mask[(kind, prn)] = h, m

    def draw(self, kind, prns, el, az, cn0=None):
        """Residuals (n_p, len(prns)) for this epoch; advances the histories."""
        f = self.f[kind]
        L = f.L
        n_s = len(prns)
        u = _normal(self.rng, (self.n_p, n_s), self.antithetic)
        m0, s0 = f.r_mean.item(), f.r_std.item()
        lags = np.zeros((self.n_p, n_s, L))
        masks = np.zeros((self.n_p, n_s, L))
        for j, p in enumerate(prns):
            if (kind, p) not in self.hist:
                self.seed(kind, p, [])
            lags[:, j], masks[:, j] = self.hist[(kind, p)], self.mask[(kind, p)]
        lags = np.clip(lags, m0 - self.clip * s0, m0 + self.clip * s0)
        rep = lambda a: np.repeat(np.asarray(a, float)[None, :], self.n_p, 0).reshape(-1)
        ctx = flows.context_arrays(rep(el), rep(az), np.full(self.n_p * n_s, self.env),
                                   lags.reshape(self.n_p * n_s, L), masks.reshape(self.n_p * n_s, L), m0, s0,
                                   rep(cn0) if (cn0 is not None and getattr(f, "cn0_ctx", False)) else None)
        with torch.no_grad():
            r = f.from_noise(torch.as_tensor(u.reshape(-1), dtype=torch.float32),
                             torch.as_tensor(ctx)).numpy().astype(float).reshape(self.n_p, n_s)
        for j, p in enumerate(prns):
            if L:
                h, m = self.hist[(kind, p)], self.mask[(kind, p)]
                self.hist[(kind, p)] = np.concatenate([r[:, j:j + 1], h[:, :-1]], 1)
                self.mask[(kind, p)] = np.concatenate([np.ones((self.n_p, 1)), m[:, :-1]], 1)
        return r, u


class WhiteGenerator:
    """Residuals from the filter's white elevation model (ablation / no flows)."""

    def __init__(self, sigma_a, n_p, rng, antithetic=True):
        self.a, self.n_p, self.rng, self.antithetic = dict(sigma_a), n_p, rng, antithetic

    def reset(self):
        pass

    def seed(self, *a, **k):
        pass

    def draw(self, kind, prns, el, az, cn0=None):
        se = np.maximum(np.sin(np.asarray(el)), 0.1)
        sd = self.a[kind] * np.sqrt(1.0 + 1.0 / se**2)
        u = _normal(self.rng, (self.n_p, len(prns)), self.antithetic)
        return u * sd[None, :], u


def _normal(rng, shape, antithetic):
    """Standard normal draws; antithetic: rows i and n/2 + i are negatives (n even)."""
    n = shape[0]
    if not antithetic or n < 2:
        return rng.standard_normal(shape)
    h = rng.standard_normal(((n + 1) // 2,) + tuple(shape[1:]))
    return np.concatenate([h, -h])[:n]


def sample_particles(post, n_p, rng, antithetic=True):
    """Error-state draws dx^(i) ~ N(0, P+) about the trusted posterior's nominal
    state (antithetic pairs by default); returns the particle positions,
    velocities and clocks."""
    P = 0.5 * (post.P + post.P.T)
    w, Vt = np.linalg.eigh(P)
    A = Vt * np.sqrt(np.clip(w, 0.0, None))
    dx = _normal(rng, (n_p, P.shape[0]), antithetic) @ A.T
    return {"dx": dx, "r": post.r[None, :] + dx[:, R], "v": post.v[None, :] + dx[:, V],
            "b": post.b + dx[:, CB], "d": post.d + dx[:, CD], "cc": post.cc + dx[:, CC]}


def recover(t, pred, post, rows_trusted, rows_spoofed, sats, gen, n_p, rng, use=("rho", "rhodot", "tdcp"),
            weight_fn=None, antithetic=True):
    """One epoch of counterfactual recovery.

    pred: NavFilter at the trusted prediction (x_bar_k, P_k) -- not modified.
    post: NavFilter after the trusted update (abduction target).
    rows_trusted / rows_spoofed: DataFrames of this epoch's observations of T_k
    and S_A (the spoofed ones are only used for their PRNs).
    gen: ResidualGenerator or WhiteGenerator.
    Returns dict r_cf (3,), cov_pos (3,3) = Sigma^cf_p, b_cf, Sigma_cf (full
    error-state covariance of the particles), info (UpdateInfo of the
    counterfactual update), particles.
    """
    parts = sample_particles(post, n_p, rng, antithetic)
    w = np.full(n_p, 1.0 / n_p) if weight_fn is None else weight_fn(parts)
    prns = [int(p) for p in rows_spoofed.prn if int(p) in sats]
    # --- prediction of the counterfactual observables of S_A, per particle
    cf = {}
    if prns:
        el = np.array([sats[p].el for p in prns])
        az = np.array([sats[p].az for p in prns])
        for kind in KINDS_CF:
            if kind not in use:
                continue
            res, _ = gen.draw(kind, prns, el, az)
            if kind == "rho":
                m = np.array([[physics.m_rho(parts["r"][i], parts["b"][i] + parts["cc"][i], sats[p])
                               for p in prns] for i in range(n_p)])
            else:
                m = np.array([[physics.m_rhodot(parts["r"][i], parts["v"][i], parts["d"][i], sats[p])
                               for p in prns] for i in range(n_p)])
            cf[kind] = m + res                       # (n_p, |S_A|)
    # --- one update of Pi at the prediction (gain and h are particle-independent)
    tmpl = pd.DataFrame({"prn": prns,
                         "rho": cf["rho"][0] if "rho" in cf else np.nan,
                         "rhodot": cf["rhodot"][0] if "rhodot" in cf else np.nan,
                         "phi": np.nan, "lli": 0, "cn0": np.nan, "lock": np.nan})
    rows = pd.concat([rows_trusted, tmpl], ignore_index=True) if prns else rows_trusted
    f = pred.copy()
    n_ev = len(getattr(f, "resync_events", []))
    if len(getattr(post, "resync_events", [])) > n_ev:
        # The trusted update of this epoch saw a receiver-time resync. The dry
        # update below would not: the generated rows carry no new-arc flag, so
        # not every channel looks restarted (ds8, 2026-12-18: the guard after
        # the dry update never fired and 0.3-0.6 Mm errors remained).
        return None
    info = f.gnss_update(t, rows, sats, use=use, gate=lambda _: False)
    if info is None or len(getattr(f, "resync_events", [])) > n_ev:
        # Receiver-time resync at this epoch: the observed rows jump with the
        # receiver clock (24 000 km in ds8) while the generated rows follow
        # the trusted clock, so no counterfactual update is formed; the caller
        # reports the trusted posterior (ds8, 2026-12-18: 2 epochs, 0.3-0.6 Mm).
        return None
    # per-particle measurement vectors, in the update's row order
    Z = np.repeat(info.z[None, :], n_p, 0)
    col = {p: j for j, p in enumerate(prns)}
    for i_row, (kind, prn) in enumerate(info.labels):
        if prn in col and kind in cf:
            Z[:, i_row] = cf[kind][:, col[prn]]
    DX = (Z - info.h[None, :]) @ info.K.T          # (n_p, n_err)
    r_out = pred.r[None, :] + DX[:, R]
    b_out = pred.b + DX[:, CB]
    r_cf = w @ r_out
    b_cf = float(w @ b_out)
    # Sigma^cf: weighted covariance of the particle states about x_cf
    dr = parts["r"] - r_cf[None, :]
    cov_pos = (w[:, None] * dr).T @ dr
    return {"r_cf": r_cf, "b_cf": b_cf, "cc_cf": float(pred.cc + w @ DX[:, CC]),
            "cov_pos": cov_pos, "info": info, "r_out": r_out, "w": w, "particles": parts,
            "n_spoofed": len(prns)}
