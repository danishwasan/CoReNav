"""Synthetic GPS observables along a true trajectory, for filter tests.

The observables follow the closed-form models m^iota with white Gaussian
noise whose variance is the filter's own R (configs/ekf.yaml), plus the
filter's Gauss-Markov pseudorange error when measurement.rho_gm is set, and a receiver
clock that follows the filter's own clock model. A filter run on these data
should therefore be statistically consistent; this is what the NEES tests
check. (The P3 simulator for the paper uses block-bootstrapped real residuals
instead; see development log, S5.)
"""
import numpy as np
import pandas as pd

from ..models import physics


def simulate_clock(t, rng, S_b, S_d, b0=0.0, d0=0.0):
    """Receiver clock bias b (m) and drift d (m/s): integrated random walk."""
    n = len(t)
    b, d = np.empty(n), np.empty(n)
    b[0], d[0] = b0, d0
    for k in range(n - 1):
        dt = t[k + 1] - t[k]
        d[k + 1] = d[k] + np.sqrt(S_d * dt) * rng.standard_normal()
        b[k + 1] = b[k] + d[k] * dt + np.sqrt(S_b * dt) * rng.standard_normal()
    return b, d


def simulate_observables(traj, epoch_idx, clock_b, clock_d, eph, cfg, rng,
                         prns=None, amb_sigma=1e3):
    """Observables at traj.t[epoch_idx].

    clock_b, clock_d: true receiver clock at all trajectory samples.
    Returns a DataFrame with columns t, prn, rho, rhodot, phi, cn0, lli, flag.
    Each satellite gets one random carrier-phase offset (the ambiguity A^s);
    lli = 1 at its first epoch. The phase error is a random walk whose
    epoch-to-epoch increment has the filter's TDCP variance, so the TDCP noise
    is white, as the filter assumes. Real 10-Hz TDCP residuals are not white:
    their lag-1 correlation is about -0.47 on cleanStatic (mostly white phase
    noise plus a slow wander), which the flows model and the filter's white R
    treats conservatively (development log, D1).
    """
    m = cfg["measurement"]
    mask = np.deg2rad(m["el_mask_deg"])
    prns = prns if prns is not None else eph.prns
    amb = {p: amb_sigma * rng.standard_normal() for p in prns}
    seen = set()
    walk = {p: 0.0 for p in prns}
    gm_on = m.get("rho_gm", False)
    eps, t_eps = {}, {}
    rows = []
    for k in epoch_idx:
        t, p, v = traj.t[k], traj.r[k], traj.v[k]
        b, d = clock_b[k], clock_d[k]
        for prn in prns:
            s = physics.satellite_state(eph, prn, t, p, b)
            if s is None or s.el < mask:
                continue
            se2 = max(np.sin(s.el), 0.1) ** 2
            f = 1.0 + 1.0 / se2
            if gm_on:
                # Gauss-Markov error, exact discretization; white part on top.
                sd = m["rho_gm_sigma_a_m"] * np.sqrt(f)
                if prn not in eps:
                    eps[prn] = sd * rng.standard_normal()
                else:
                    a_ = np.exp(-(t - t_eps[prn]) / m["rho_gm_tau_s"])
                    eps[prn] = a_ * eps[prn] + sd * np.sqrt(1 - a_**2) * rng.standard_normal()
                t_eps[prn] = t
                rho = (physics.m_rho(p, b, s) + eps[prn]
                       + m["rho_white_sigma_a_m"] * np.sqrt(f) * rng.standard_normal())
            else:
                rho = physics.m_rho(p, b, s) + m["rho_sigma_a_m"] * np.sqrt(f) * rng.standard_normal()
            rhodot = (physics.m_rhodot(p, v, d, s)
                      + m["rhodot_sigma_a_mps"] * np.sqrt(f) * rng.standard_normal())
            walk[prn] += m["tdcp_sigma_a_m"] * np.sqrt(f) * rng.standard_normal()
            phi = physics.m_phi(p, b, s) + amb[prn] + walk[prn]
            rows.append((t, prn, rho, rhodot, phi, np.nan, int(prn not in seen), 0))
            seen.add(prn)
    return pd.DataFrame(rows, columns=["t", "prn", "rho", "rhodot", "phi", "cn0", "lli", "flag"])
