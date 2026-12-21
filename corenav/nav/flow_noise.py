"""Flow-based measurement noise for the filter Pi (paper: R_k from the flows).

STATUS 2026-12-09: NOT USABLE FOR Pi AS IS. On real cleanStatic the filter
locked onto a position ~8 m from the reference with sigma_pos 5 cm and 36% of
epochs above chi2_0.999. Conditioning on residuals at the filter's own
posterior lets the flow explain the filter's position error as persistent
multipath, so the pseudoranges stop correcting it. Kept for the record and for
the recovery stage, where the context comes from the trusted or reference
trajectory. See the development log, "Flows in Pi".

For each measurement row (type iota, satellite s) at epoch k, the trained flow
g^iota gives the conditional distribution of the residual given the context
e^s_k, which includes the last L residuals of the same satellite and arc. The
filter uses its Gaussian approximation:

    y = m^iota(x_k) + mu_k + w,   w ~ N(0, sigma_k^2),

i.e. the predicted measurement is shifted by the conditional mean mu_k (the
part of the residual predictable from its own past: multipath persistence) and
R_k = diag(sigma_k^2). Both are computed on a dense grid in u (flows.cond_moments).

Residual definition at run time matches training (corenav.models.residuals):
the residual of epoch k-j is y - m^iota at the filter's *posterior* position of
that epoch, minus the weighted common mode over the satellites of that epoch
(the clock absorbs it, as in training). TDCP residuals are first differences
of the phase residual within one arc.

Out-of-distribution guard: the standardized lagged residuals are clipped to
+-LAG_CLIP (training data reach |z| <= 5.4), and a row whose conditional
variance is non-finite or exceeds VAR_MAX_FACTOR times the flow's marginal
training variance falls back to the filter's white model. During convergence
the filter's own corrections enter the posterior-based residuals (cm to m),
which is far outside the TDCP training range (std ~1 mm).

Caveat (development log): the lagged residuals depend on the filter's own past
estimates, so a slow shift that entered the posterior is partly "explained"
by the context. That is acceptable for the trusted filter; the mechanism-shift
test uses the inertial-only reference instead.
"""
from collections import deque
from pathlib import Path

import numpy as np

from ..models import flows, physics

KINDS = ("rho", "rhodot", "tdcp")
LAG_CLIP = 6.0
VAR_MAX_FACTOR = 25.0


def _w(el):
    s = np.maximum(np.sin(el), 0.1)
    return 1.0 / (1.0 + 1.0 / s**2)


class FlowNoise:
    def __init__(self, model_dir, env=0, kinds=KINDS, max_gap_s=0.15, var_floor=None):
        model_dir = Path(model_dir).expanduser()
        self.flows = {k: flows.load(model_dir / f"{k}.pt") for k in kinds}
        self.L = {k: f.L for k, f in self.flows.items()}
        self.env, self.max_gap = env, max_gap_s
        self.var_floor = var_floor or {"rho": 0.01, "rhodot": 1e-4, "tdcp": 1e-8}
        self.hist = {}              # (kind, prn) -> deque of residuals (newest last)
        self.last_t = {}            # (kind, prn) -> time of the newest residual
        self.prev_phi = {}          # prn -> (t, phi - m_phi(r_post, 0))

    # ------------------------------------------------------------ history
    def _lags(self, kind, prn, t):
        L = self.L[kind]
        lags, mask = np.zeros(L), np.zeros(L)
        key = (kind, prn)
        if key in self.hist and t - self.last_t[key] <= self.max_gap + 1e-6:
            h = list(self.hist[key])[::-1][:L]
            lags[:len(h)] = h
            mask[:len(h)] = 1.0
        return lags, mask

    def _push(self, kind, prn, t, r):
        key = (kind, prn)
        if key not in self.hist or t - self.last_t[key] > self.max_gap + 1e-6:
            self.hist[key] = deque(maxlen=max(self.L[kind], 1))
        self.hist[key].append(r)
        self.last_t[key] = t

    def _reset(self, prn):
        for k in KINDS:
            self.hist.pop((k, prn), None)
        self.prev_phi.pop(prn, None)

    # ------------------------------------------------------------ interface
    def prepare(self, t, rows, sats):
        """{(kind, prn): (mu, var)} for the rows of this epoch (call before the update)."""
        for o in rows:
            if getattr(o, "lli", 0):
                self._reset(o.prn)           # new arc: no context across a slip / restart
        out = {}
        for kind, f in self.flows.items():
            prns = [o.prn for o in rows if o.prn in sats]
            if not prns:
                continue
            el = [sats[p].el for p in prns]
            az = [sats[p].az for p in prns]
            L = self.L[kind]
            lags = np.zeros((len(prns), L))
            masks = np.zeros((len(prns), L))
            for i, p in enumerate(prns):
                lags[i], masks[i] = self._lags(kind, p, t)
            m0, s0 = f.r_mean.item(), f.r_std.item()
            lags = np.clip(lags, m0 - LAG_CLIP * s0, m0 + LAG_CLIP * s0)
            ctx = flows.context_arrays(el, az, [self.env] * len(prns), lags, masks, m0, s0)
            mu, var = flows.cond_moments(f, ctx)
            var = np.maximum(var, self.var_floor[kind])
            ok = np.isfinite(mu) & np.isfinite(var) & (var <= VAR_MAX_FACTOR * s0**2)
            self.n_fallback = getattr(self, "n_fallback", 0) + int((~ok).sum())
            out.update({(kind, p): (float(m), float(v))
                        for p, m, v, g in zip(prns, mu, var, ok) if g})
        return out

    def record(self, t, rows, sats, r_post, v_post):
        """Push this epoch's residuals at the posterior position (call after the update)."""
        rows = [o for o in rows if o.prn in sats]
        if len(rows) < 2:
            return
        el = np.array([sats[o.prn].el for o in rows])
        w = _w(el)
        res = {}
        rr = np.array([o.rho - physics.m_rho(r_post, 0.0, sats[o.prn]) for o in rows])
        rd = np.array([o.rhodot - physics.m_rhodot(r_post, v_post, 0.0, sats[o.prn]) for o in rows])
        for kind, x in (("rho", rr), ("rhodot", rd)):
            ok = np.isfinite(x)
            if ok.sum() >= 2:
                cm = np.sum(w[ok] * x[ok]) / np.sum(w[ok])
                res[kind] = {o.prn: xi - cm for o, xi, k in zip(rows, x, ok) if k}
        # TDCP: difference of the phase residual within the arc.
        raw = {o.prn: o.phi - physics.m_phi(r_post, 0.0, sats[o.prn]) for o in rows
               if np.isfinite(o.phi)}
        d = {}
        for p, x in raw.items():
            if p in self.prev_phi and t - self.prev_phi[p][0] <= self.max_gap + 1e-6:
                d[p] = x - self.prev_phi[p][1]
        if len(d) >= 2:
            wd = {o.prn: wi for o, wi in zip(rows, w)}
            cm = sum(wd[p] * v for p, v in d.items()) / sum(wd[p] for p in d)
            res["tdcp"] = {p: v - cm for p, v in d.items()}
        self.prev_phi = {p: (t, x) for p, x in raw.items()}
        for kind, rk in res.items():
            if kind in self.flows:
                for p, v in rk.items():
                    self._push(kind, p, t, v)
