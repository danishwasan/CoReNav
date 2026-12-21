"""Mechanism-shift test (paper Sec. IV-C, Eqs. predll and cusum).

For every satellite, its observables are compared with an inertial-only
prediction of the state: the trusted posterior at the reference epoch k0,
propagated with the IMU and updated with the odometry only, so no GNSS channel
the attacker can reach enters the reference.

Reference epoch. Without alarms, k0 trails the current epoch by W epochs
(all statistics stayed below tau0 for the W epochs since k0). As soon as any
statistic exceeds tau0, k0 is frozen; it slides again once every statistic has
stayed below tau0 for W epochs.

Predictive log-likelihood. Linearized around the inertial prediction
x_in with covariance P_in, and with the Gaussian approximation (mu, sigma^2)
of the residual mechanism g_theta given its context (elevation, azimuth,
environment and the last L residuals of the same satellite, computed along
the inertial prediction), the observables of satellite s are predicted as

    y^s ~ N(m(x_in) + mu^s, H_s P_in H_s^T + diag(sigma^2)),

and the centred log-likelihood that drives the CUSUM is closed-form:

    ell - E[ell] = -1/2 (nu^T S^-1 nu - d).

(The paper's Monte Carlo evaluation of Eq. predll is replaced by this
approximation: the inertial position uncertainty, decimetres, is far wider
than the TDCP noise, ~1 mm, so a Monte Carlo integral over x is dominated by a
few samples. development log, "Shift test".)

The joint statistic stacks all satellites of the constellation with the full
covariance H P_in H^T + R, so the shared clock and position uncertainty is
accounted for once; a consistent attack on every satellite moves the joint
statistic even though each satellite alone may look plausible (Remark 1).

CUSUM: Gamma_k = max(0, Gamma_{k-1} - (ell - E ell) - kappa0).
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import chi2

from ..io.rinex import C as C_LIGHT
from ..models import flows, physics
from ..nav import ekf
from ..nav.ekf import CB, CC, CD, CLB, CLR, R, V, SensorStream, is_resync_event

KINDS = ("rho", "rhodot", "tdcp")


# ------------------------------------------------------------------ models
class GaussianResidualModel:
    """mu = 0, sigma^2 = a^2 (1 + 1/sin^2 el): the filter's white model."""

    L = 0

    def __init__(self, a):
        self.a = dict(a)                       # kind -> a

    def moments(self, kind, el, az, lags, masks, cn0=None):
        se = np.maximum(np.sin(np.asarray(el)), 0.1)
        return np.zeros(len(se)), self.a[kind] ** 2 * (1.0 + 1.0 / se**2)


class FlowResidualModel:
    """Conditional moments of the trained flows (corenav.models.flows).

    model_dirs: {kind: directory} overrides model_dir per observable kind.
    The TDCP flow must be lag-free (L = 0) in this test: lags computed along
    the inertial prediction carry its velocity error (cm per epoch, against a
    ~1 mm TDCP noise), and a lagged flow then extrapolates its conditional
    mean and collapses its variance (development log, "Decomposition"), so
    scripts/run_shift_real.py takes TDCP from the L0 set."""

    def __init__(self, model_dir, env=0, lag_clip=6.0, model_dirs=None):
        from pathlib import Path
        dirs = {k: Path(model_dir) for k in KINDS}
        dirs.update({k: Path(v) for k, v in (model_dirs or {}).items()})
        self.f = {k: flows.load(dirs[k].expanduser() / f"{k}.pt") for k in KINDS}
        self.L = max(f.L for f in self.f.values())
        self.env, self.clip = env, lag_clip

    def moments(self, kind, el, az, lags, masks, cn0=None):
        f = self.f[kind]
        if f.L == 0:
            n = len(el)
            lags, masks = np.zeros((n, 0)), np.zeros((n, 0))
        m0, s0 = f.r_mean.item(), f.r_std.item()
        lags = np.clip(lags[:, :f.L], m0 - self.clip * s0, m0 + self.clip * s0)
        ctx = flows.context_arrays(el, az, [self.env] * len(el), lags, masks[:, :f.L], m0, s0,
                                   cn0 if getattr(f, "cn0_ctx", False) else None)
        return flows.cond_moments(f, ctx)


def residual_model_from_cfg(cfg):
    m = cfg["measurement"]
    return GaussianResidualModel({"rho": m["rho_sigma_a_m"], "rhodot": m["rhodot_sigma_a_mps"],
                                  "tdcp": m["tdcp_sigma_a_m"]})


# ------------------------------------------------------------------ helpers
@dataclass
class Epoch:
    t: float
    rows: list                 # observation rows (prn, rho, rhodot, phi, lli)
    sats: dict                 # prn -> SatState
    post: object = None        # trusted filter posterior at this epoch (NavFilter copy)
    x_in: dict = field(default_factory=dict)   # inertial state used for the lags


def _w(el):
    s = np.maximum(np.sin(el), 0.1)
    return 1.0 / (1.0 + 1.0 / s**2)


def epoch_residuals(ep, prev, r, v, r_prev, cn0_min=-np.inf, lock_min=-np.inf):
    """Residuals of one epoch at position r / velocity v, training definition:
    rho and rhodot minus the weighted epoch common mode; TDCP = difference of
    the phase residual to the previous epoch (same arc), minus its common mode.
    prev: the previous Epoch (or None); r_prev: position used for it."""
    rows = [o for o in ep.rows if o.prn in ep.sats]
    if len(rows) < 2:
        return {}
    el = np.array([ep.sats[o.prn].el for o in rows])
    w = _w(el)
    out = {}
    for kind in ("rho", "rhodot"):
        if kind == "rho":
            x = np.array([o.rho - physics.m_rho(r, 0.0, ep.sats[o.prn]) for o in rows])
        else:
            x = np.array([o.rhodot - physics.m_rhodot(r, v, 0.0, ep.sats[o.prn])
                          if not getattr(o, "lock", np.nan) < lock_min else np.nan for o in rows])
        ok = np.isfinite(x)
        if ok.sum() >= 2:
            cm = np.sum(w[ok] * x[ok]) / np.sum(w[ok])
            out[kind] = {o.prn: xi - cm for o, xi, k in zip(rows, x, ok) if k}
    if prev is not None:
        pp = {o.prn: o for o in prev.rows if o.prn in prev.sats}
        d, wd = {}, {}
        for o, wi in zip(rows, w):
            if (o.lli or o.prn not in pp or not np.isfinite(o.phi) or not np.isfinite(pp[o.prn].phi)
                    or not getattr(o, "cn0", np.inf) >= cn0_min or getattr(o, "lock", np.nan) < lock_min):
                continue
            a = o.phi - physics.m_phi(r, 0.0, ep.sats[o.prn])
            b = pp[o.prn].phi - physics.m_phi(r_prev, 0.0, prev.sats[o.prn])
            d[o.prn], wd[o.prn] = a - b, wi
        if len(d) >= 2:
            cm = sum(wd[p] * x for p, x in d.items()) / sum(wd.values())
            out["tdcp"] = {p: x - cm for p, x in d.items()}
    return out


# ------------------------------------------------------------------ attribution policy
class JointAttribution:
    """Latched spoofed set from the shift test, with attribution of joint alarms.

    Per epoch (after ShiftDetector.step): satellites with Gamma^s > tau are
    flagged; a joint alarm that they do not explain, or a joint CUSUM over the
    satellites still trusted that crosses tau_J, is attributed by
    ShiftDetector.attribute to the smallest set whose removal leaves the rest
    consistent with the inertial prediction. If no such set of at least 4
    satellites remains, or fewer than min_trusted satellites in view are
    still trusted, the whole constellation is excluded (Remark 1). In
    addition, run_p1.py skips the trusted update in any epoch with fewer than
    5 trusted satellites in view (--min-trusted), without latching: a latched
    rule at 5 excluded every satellite after a momentary dip of the honest
    constellation (P2 one-constellation push, 2026-12-20). A spoofed
    satellite whose shift stays below the detectable level (e.g. a position
    push nearly orthogonal to its line of sight) can remain trusted; its
    effect is covered by the inertial-anchor protection level.
    Flags are latched for the rest of the run: as P^in grows the test loses
    power, so a statistic that falls back is not evidence that the attack
    ended (ds4: Gamma_J decayed from 3969 to 29 within 55 s of the capture).
    attribute=False reproduces the earlier rule (every joint alarm excludes
    the whole constellation)."""

    def __init__(self, det, alpha=1e-3, attribute=True, min_trusted=4):
        self.det, self.alpha, self.attr, self.min_trusted = det, alpha, attribute, min_trusted
        self.latched, self.all, self.GJ_rest = set(), False, 0.0

    def update(self, res, prns):
        det = self.det
        S_det = set(int(p) for p in res["S_A"])
        per_sat = {int(p) for p, g in res["Gamma"].items() if g > det.tau}
        if det.last is not None and res["ready"] and not self.all:
            q, k = det.quad_rest(*det.last, self.latched | per_sat)
            if k:
                inc = 0.5 * (q - k)
                if det.clip_alpha is not None:
                    inc = min(inc, 0.5 * (chi2.ppf(1 - det.clip_alpha, k) - k))
                n_rest = len(set(int(p) for p in det.last[2]) - self.latched - per_sat)
                self.GJ_rest = max(0.0, self.GJ_rest + inc - det.kappa0 * np.sqrt(max(n_rest, 1)))
        joint_only = bool(S_det) and not (per_sat & S_det)
        if not self.all and (joint_only or self.GJ_rest > det.tau_joint):
            A = det.attribute(self.latched | per_sat, alpha=self.alpha) if self.attr else None
            if A is None:
                self.all = True
            else:
                per_sat |= A
            self.GJ_rest = 0.0
        self.latched |= per_sat
        prns = set(int(p) for p in prns)
        if self.latched and not self.all and len(prns - self.latched) < self.min_trusted:
            self.all = True                 # too few trusted satellites for a fix: full capture
        return set(prns) if self.all else (self.latched & prns), per_sat


# ------------------------------------------------------------------ detector
class ShiftDetector:
    def _clip(self, q, d):
        if self.clip_alpha is None:
            return q
        return min(q, float(chi2.ppf(1.0 - self.clip_alpha, d)))

    def __init__(self, model, sensors, cfg, W=50, tau0=5.0, tau=20.0, kappa0=0.5,
                 tau_joint=None, kinds=KINDS, resync_min_gap_s=0.15, warmup_s=10.0,
                 freeze_at=None, clip_alpha=None):
        """tau, tau0, kappa0 per satellite; the joint statistic uses
        kappa0 * sqrt(n_sat) (its spread grows with the number of satellites)
        and tau_joint (default tau). All are calibrated on attack-free data.

        clip_alpha: robust CUSUM. The increment -(ell - E ell) = (q - d) / 2 of
        each epoch, with q = nu^T S^-1 nu and d its dimension, is computed with
        q clipped at the chi^2_d quantile 1 - clip_alpha, i.e. at the
        (1 - clip_alpha) quantile of its attack-free distribution. A single
        corrupted epoch (an undeclared cycle slip or Doppler outlier) then adds
        at most a bounded amount, while a persistent shift still accumulates
        at that rate. None = no clipping."""
        self.clip_alpha = clip_alpha
        self.model, self.sensors, self.cfg = model, sensors, cfg
        self.cn0_min = cfg["measurement"].get("tdcp_cn0_min_dbhz", -np.inf)
        self.lock_min = cfg["measurement"].get("carrier_lock_min", -np.inf)
        self.W, self.tau0, self.tau, self.kappa0 = W, tau0, tau, kappa0
        self.tau_joint = tau if tau_joint is None else tau_joint
        # No reference before the trusted filter has converged after a start
        # or a reset; freeze_at (GPS s) forces a freeze for diagnostics.
        self.warmup_s, self.freeze_at = warmup_s, freeze_at
        self.kinds = kinds
        self.min_gap = resync_min_gap_s
        self.mask = np.deg2rad(cfg["measurement"]["el_mask_deg"])
        self.reset()

    def reset(self):
        self.hist = deque()                 # Epochs, oldest first (from k0 - L on)
        self.k0 = None                      # index into hist of the reference epoch
        self.frozen = False
        self.calm = 0                       # epochs with all statistics < tau0
        self.G = {}                         # prn -> Gamma
        self.GJ = 0.0                       # joint Gamma
        self.last_t = None
        self.t_start = None
        self.n_resets = getattr(self, "n_resets", -1) + 1
        self._cache = None
        self.F_in = None                    # inertial prediction at the last step (INS-FB)
        self.jwin = deque(maxlen=self.ATTR_MAX_EPOCHS)   # (nu, S, owner) since the joint CUSUM left 0
        self.last = None                    # (nu, S, owner) of the last epoch

    # -------------------------------------------------------- attribution
    ATTR_MAX_EPOCHS = 100

    @staticmethod
    def quad_rest(nu, S, owner, excl):
        """nu_r^T S_rr^-1 nu_r and its dimension over the rows of satellites
        not in `excl` (the joint statistic of the remaining satellites; the
        inertial prediction is shared, so S_rr keeps the cross-covariances)."""
        i = ~np.isin(owner, list(excl)) if excl else np.ones(len(owner), bool)
        if not i.any():
            return 0.0, 0
        Si = S[np.ix_(i, i)]
        return float(nu[i] @ np.linalg.solve(Si, nu[i])), int(i.sum())

    def attribute(self, excl=frozenset(), alpha=1e-3, min_keep=4):
        """Attribution of a joint alarm: the smallest set A (greedy) such that
        the joint statistic of the remaining satellites, summed over the
        window of the joint CUSUM, is consistent with chi^2 at level alpha.

        Greedy step: remove the satellite whose removal lowers the windowed
        statistic the most. Returns A (satellites besides `excl`), or None
        when no proper subset of at least min_keep satellites is consistent (the
        attack is then treated as a capture of the whole constellation). This
        is fault exclusion on the innovations against the inertial prediction
        (cf. RAIM FDE, whose reference is the GNSS solution itself): it keeps
        a consistent full capture total (every satellite stays inconsistent
        with the inertial reference, Remark 1) while a partial capture leaves
        the honest satellites trusted."""
        if not self.jwin:
            return set()
        sats = sorted({int(p) for _, _, ow in self.jwin for p in ow} - set(excl))
        ex = set(excl)

        def stat(e):
            T = d = 0
            for nu, S, ow in self.jwin:
                q, k = self.quad_rest(nu, S, ow, e)
                T += q
                d += k
            return T, d

        A = set()
        while True:
            T, d = stat(ex | A)
            if d == 0 or T <= chi2.ppf(1.0 - alpha, d):
                break
            rest = [p for p in sats if p not in A]
            if len(rest) <= min_keep:
                return None
            # largest drop in excess over the expected value (T - d)
            best = min(rest, key=lambda p: (lambda Td: Td[0] - Td[1])(stat(ex | A | {p})))
            A.add(best)
        return A

    # -------------------------------------------------------- inertial ref
    def _inertial(self, t):
        """Propagate the k0 posterior to t with IMU + odometry; record the
        inertial state at every intermediate GNSS epoch (for the lags) and
        keep a clone of the previous epoch (for TDCP).

        While k0 stays the same epoch (frozen reference), the inertial filter
        is cached and only advanced over the last interval, so the cost per
        epoch does not grow with the time since k0."""
        ep0 = self.hist[self.k0]
        c = getattr(self, "_cache", None)
        if c is not None and c["k0_t"] == ep0.t:
            F, st = c["F"], c["st"]
            last = self.hist[-1]
            if last.t > F.t:                    # bring it to the previous epoch first
                st.advance(F, last.t)
                last.x_in = {"r": F.r.copy(), "v": F.v.copy()}
                last.__dict__.pop("_res", None)
                F._clone()
            Fc = F.copy()
            st2 = SensorStream(self.sensors)
            st2.k = st.k
            if hasattr(st, "j"):
                st2.j = st.j
            st2.advance(Fc, t)
            return Fc
        F = ep0.post.copy()
        F.gm, F.gm_val, F.gm_var = {}, {}, {}           # residual models handle multipath
        keep = [i for i in range(F.n) if i < ekf.N_STATE]
        F.P = F.P[np.ix_(keep, keep)]
        st = SensorStream(self.sensors)
        st.k = max(int(np.searchsorted(self.sensors.t_imu, F.t + st.EPS, side="right")) - 1, 0)
        for ep in list(self.hist)[self.k0 + 1:]:
            st.advance(F, ep.t)
            ep.x_in = {"r": F.r.copy(), "v": F.v.copy()}
            ep.__dict__.pop("_res", None)          # the inertial path changed with k0
            F._clone()
        self._cache = {"k0_t": ep0.t, "F": F, "st": st}
        Fc = F.copy()
        st2 = SensorStream(self.sensors)
        st2.k = st.k
        if hasattr(st, "j"):
            st2.j = st.j
        st2.advance(Fc, t)
        return Fc

    def _lags(self, kind, prn, L):
        """Last L residuals of (kind, prn) along the inertial prediction."""
        lags, masks = np.zeros(L), np.zeros(L)
        h = list(self.hist)
        j = 0
        for i in range(len(h) - 1, self.k0, -1):
            if j >= L:
                break
            ep, prev = h[i], h[i - 1]
            if not ep.x_in or (prev.x_in == {} and i - 1 != self.k0):
                break
            rp = prev.x_in["r"] if prev.x_in else prev.post.r
            res = ep.__dict__.setdefault("_res", epoch_residuals(ep, prev, ep.x_in["r"], ep.x_in["v"], rp,
                                                                   self.cn0_min, self.lock_min))
            if kind not in res or prn not in res[kind]:
                break
            lags[j], masks[j] = res[kind][prn], 1.0
            j += 1
        return lags, masks

    # -------------------------------------------------------- the test
    def _is_resync(self, t, rows):
        starts = self.__dict__.setdefault("arc_start_t", {})
        for o in rows:
            if getattr(o, "lli", 0) == 1:
                starts[o.prn] = t
        ev = is_resync_event(t, rows, getattr(self, "last_full_t", None), starts, self.min_gap)
        if sum(np.isfinite(o.rho) for o in rows) >= 4:
            self.last_full_t = t
        return ev

    def step(self, t, obs, sats):
        """Statistics at epoch t (call after the trusted filter's prediction,
        before its update). Returns dict with S_A (set of PRNs), Gamma, GJ,
        ell (per PRN), k0_t, ready."""
        rows = [o for o in obs.itertuples() if o.prn in sats and sats[o.prn].el >= self.mask]
        if self._is_resync(t, rows):
            self.reset()                      # receiver event: no reference across it
        self.last_t = t
        if self.t_start is None:
            self.t_start = t
        self.cur = Epoch(t, rows, sats)
        ready = self.k0 is not None
        out = {"S_A": set(), "Gamma": dict(self.G), "GJ": self.GJ, "ell": {}, "ready": ready,
               "k0_t": self.hist[self.k0].t if ready else None}
        if not ready:
            return out
        F = self._inertial(t)
        self.F_in = F
        prev = self.hist[-1]
        prev_rows = {o.prn: o for o in prev.rows}
        n = F.n
        H, nu, var, owner, kk, mus = [], [], [], [], [], []
        for kind in self.kinds:
            prns, el, az, LG, MK, hh, zz, HH, CN = [], [], [], [], [], [], [], [], []
            for o in rows:
                s = sats[o.prn]
                u = physics.unit_sat_to_platform(F.r, s)
                row = np.zeros(n)
                if kind == "rho" and np.isfinite(o.rho):
                    row[R] = u; row[CB] = 1.0; row[CC] = 1.0
                    z, h = o.rho, physics.m_rho(F.r, F.b + F.cc, s)
                elif (kind == "rhodot" and np.isfinite(o.rhodot)
                      and not getattr(o, "lock", np.nan) < self.lock_min):
                    row[V] = u; row[CD] = 1.0
                    z, h = o.rhodot, physics.m_rhodot(F.r, F.v, F.d, s)
                elif (kind == "tdcp" and not o.lli and o.prn in prev_rows and o.prn in prev.sats
                      and np.isfinite(o.phi) and np.isfinite(prev_rows[o.prn].phi)
                      and getattr(o, "cn0", np.inf) >= self.cn0_min
                      and not getattr(o, "lock", np.nan) < self.lock_min):
                    s0 = prev.sats[o.prn]
                    u0 = physics.unit_sat_to_platform(F.r_c, s0)
                    row[R] = u; row[CB] = 1.0; row[CLR] = -u0; row[CLB] = -1.0
                    z = o.phi - prev_rows[o.prn].phi
                    h = physics.m_phi(F.r, F.b, s) - physics.m_phi(F.r_c, F.b_c, s0)
                else:
                    continue
                lg, mk = self._lags(kind, o.prn, max(self.model.L, 1))
                prns.append(o.prn); el.append(s.el); az.append(s.az)
                CN.append(getattr(o, "cn0", np.nan))
                LG.append(lg); MK.append(mk); hh.append(h); zz.append(z); HH.append(row)
            if not prns:
                continue
            mu, sv = self.model.moments(kind, np.array(el), np.array(az), np.array(LG), np.array(MK),
                                        np.array(CN))
            for p, z, h, row, m_, v_ in zip(prns, zz, hh, HH, mu, sv):
                H.append(row); nu.append(z - h - m_); var.append(v_); owner.append(p)
                kk.append(kind); mus.append(m_)
        if not H:
            return out
        H, nu, Rm = np.array(H), np.array(nu), np.diag(var)
        S = H @ F.P @ H.T + Rm
        owner = np.array(owner)
        ell, inc = {}, {}
        for p in np.unique(owner):
            i = owner == p
            Si = S[np.ix_(i, i)]
            q = nu[i] @ np.linalg.solve(Si, nu[i])
            ell[int(p)] = -0.5 * (q - i.sum())
            inc[int(p)] = 0.5 * (self._clip(q, i.sum()) - i.sum())
        qJ = nu @ np.linalg.solve(S, nu)
        ellJ = -0.5 * (qJ - len(nu))
        # Window of the joint evidence for attribution: the epochs since the
        # joint CUSUM was last at zero (it re-starts there).
        if self.GJ <= 0.0:
            self.jwin.clear()
        self.jwin.append((nu, S, owner))
        self.last = (nu, S, owner)
        incJ = 0.5 * (self._clip(qJ, len(nu)) - len(nu))
        # CUSUM (Eq. cusum); satellites that left are dropped.
        self.G = {p: max(0.0, self.G.get(p, 0.0) + e - self.kappa0) for p, e in inc.items()}
        self.GJ = max(0.0, self.GJ + incJ - self.kappa0 * np.sqrt(len(ell)))
        S_A = {p for p, g in self.G.items() if g > self.tau}
        if self.GJ > self.tau_joint and not S_A:
            S_A = set(self.G)                 # consistent attack: the whole constellation
        # Decomposition of the joint quadratic form T = nu^T S^-1 nu into
        # additive per-entry shares c_i = nu_i (S^-1 nu)_i (sum to T exactly),
        # and the per-kind marginal tests nu_k^T S_kk^-1 nu_k.
        Sinu = np.linalg.solve(S, nu)
        kk = np.array(kk)
        Tk = {}
        for k in np.unique(kk):
            i = kk == k
            Tk[str(k)] = (float(nu[i] @ np.linalg.solve(S[np.ix_(i, i)], nu[i])), int(i.sum()))
        dec = [{"kind": str(k), "prn": int(p), "nu": float(v), "sd": float(np.sqrt(S[j, j])),
                "sd_R": float(np.sqrt(Rm[j, j])), "mu": float(m_), "c": float(v * Sinu[j])}
               for j, (k, p, v, m_) in enumerate(zip(kk, owner, nu, mus))]
        out.update(S_A=S_A, Gamma=dict(self.G), GJ=self.GJ, ell=ell, ellJ=ellJ, inc=inc, incJ=incJ,
                   T=float(nu @ Sinu), dof=len(nu), Tk=Tk, dec=dec)
        self._above_tau0 = max([*self.G.values(), self.GJ]) > self.tau0
        return out

    def commit(self, filt_post):
        """Store the trusted posterior of the current epoch and move k0."""
        ep = self.cur
        ep.post = filt_post.copy()
        self.hist.append(ep)
        above = getattr(self, "_above_tau0", False)
        self._above_tau0 = False
        if above:
            self.frozen, self.calm = True, 0
        else:
            self.calm += 1
            if self.frozen and self.calm >= self.W:
                self.frozen = False
        if self.freeze_at is not None and ep.t >= self.freeze_at and self.k0 is not None:
            self.frozen = True
            self.calm = -10**9
        if not self.frozen:
            k = len(self.hist) - 1
            k0 = k - self.W if k >= self.W else None
            if k0 is not None and self.hist[k0].t < self.t_start + self.warmup_s:
                k0 = None
            self.k0 = k0
        # Drop epochs older than k0 - 1 (k0 - 1 is needed for TDCP lags at k0 + 1).
        L = max(self.model.L, 1)
        while self.k0 is not None and self.k0 > L + 1:
            self.hist.popleft()
            self.k0 -= 1


def run_detection(filt, sensors, gnss, eph, iono, detector, use=("rho", "rhodot", "tdcp"),
                  exclude=True, odo=True, log_every=1):
    """Trusted filter + shift test over all GNSS epochs.

    exclude=True: the trusted filter uses only T_k = S \\ S_A after detection.
    With detector.clip_alpha set, an observable whose own normalised
    innovation against the inertial prediction exceeds the chi^2_1 quantile
    1 - clip_alpha is also withheld from that epoch's update (a gross error,
    e.g. an undeclared cycle slip), so it cannot enter the trusted filter and,
    through k0, the inertial reference.
    Returns a per-epoch log (DataFrame), a per-satellite Gamma log and the
    per-entry decomposition of the joint statistic (detector.dlog).
    """
    import pandas as pd
    stream = SensorStream(sensors)
    log, glog, dlog = [], [], []
    for t, rows in gnss.groupby("t", sort=True):
        if t <= filt.t:
            continue
        stream.advance(filt, t, odo=odo)
        sats = filt.satellite_states(t, rows.prn.to_numpy(), eph, iono)
        res = detector.step(t, rows, sats)
        use_rows = rows[~rows.prn.isin(res["S_A"])] if exclude else rows
        skip = None
        if getattr(detector, "clip_alpha", None) is not None and res.get("dec"):
            zmax2 = float(chi2.ppf(1.0 - detector.clip_alpha, 1))
            skip = {(d["kind"], d["prn"]) for d in res["dec"] if (d["nu"] / d["sd"]) ** 2 > zmax2}
        info = filt.gnss_update(t, use_rows, sats, use=use, skip=skip)
        detector.commit(filt)
        log.append({"t": t, "x": filt.r[0], "y": filt.r[1], "z": filt.r[2], "b": filt.b,
                    "ready": res["ready"], "k0_t": res["k0_t"], "GJ": res["GJ"],
                    "Gmax": max(res["Gamma"].values(), default=0.0), "nA": len(res["S_A"]),
                    "T": res.get("T", np.nan), "dof": res.get("dof", 0),
                    "incJ": res.get("incJ", np.nan),
                    "T_filt": np.nan if info is None else info.T,
                    "dof_filt": 0 if info is None else info.dof,
                    "sig_pos": np.sqrt(np.trace(filt.P[R, R])),
                    **{f"T_{k}": v[0] for k, v in res.get("Tk", {}).items()},
                    **{f"dof_{k}": v[1] for k, v in res.get("Tk", {}).items()}})
        for d in res.get("dec", []):
            dlog.append({"t": t, **d})
        for p, g in res["Gamma"].items():
            glog.append({"t": t, "prn": p, "Gamma": g, "ell": res["ell"].get(p, np.nan),
                         "inc": res.get("inc", {}).get(p, np.nan)})
    detector.dlog = pd.DataFrame(dlog)
    return pd.DataFrame(log), pd.DataFrame(glog)
