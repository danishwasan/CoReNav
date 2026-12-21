"""Baselines that share the observables and the navigation filter Pi
(paper Sec. V-D). Each wraps one NavFilter and decides, per epoch, which
observables it uses:

  Unprot.   all observables, no check.
  Gating    per-observable chi^2_1 innovation gate at 1 - alpha.
  RAIM-FDE  snapshot least-squares pseudorange RAIM (Parkinson): chi^2_{n-4}
            test of the weighted residuals; on failure the satellite with the
            largest normalised residual is excluded and the test repeated.
  RAIM-INS  the same fault detection and exclusion on the filter's
            innovations against the inertial-aided prediction (an
            innovation-based, inertially coupled RAIM): chi^2_dof test of
            nu^T C^-1 nu; on failure the satellite with the largest share of
            the statistic is excluded, repeated.
  INS-FB    handled by the driver: the inertial prediction from k0 while the
            mechanism-shift test is in alarm.
"""
import numpy as np
from scipy.stats import chi2

from ..models import physics
from ..nav.spp import solve_epoch


def _dry(filt, t, rows, sats, use, skip=None):
    """Innovation quantities of an update without applying it."""
    f = filt.copy()
    return f.gnss_update(t, rows, sats, use=use, gate=lambda _: False, skip=skip)


def gating_skip(filt, t, rows, sats, use, alpha):
    info = _dry(filt, t, rows, sats, use)
    if info is None:
        return set()
    z2 = info.nu**2 / np.diag(info.S)
    thr = chi2.ppf(1.0 - alpha, 1)
    return {lab for lab, v in zip(info.labels, z2) if v > thr}


def raim_fde_exclude(eph, t, rows, iono, alpha, sigma_a=1.5, max_excl=None, el_mask_deg=10.0):
    """Snapshot pseudorange RAIM with sequential exclusion. Returns the set of
    excluded PRNs and whether the final subset passed the test."""
    excl = set()
    cur = rows
    n0 = int(np.isfinite(rows.rho).sum())
    max_excl = n0 - 5 if max_excl is None else max_excl
    while True:
        sol = solve_epoch(eph, t, cur, iono, sigma_a=sigma_a, el_mask_deg=el_mask_deg)
        if sol is None:
            return excl, False
        n = len(sol["res"])
        if n <= 4:
            return excl, False
        se = np.maximum(np.sin(np.array(sol["el"])), 0.1)
        var = sigma_a**2 * (1.0 + 1.0 / se**2)
        sse = float(np.sum(sol["res"]**2 / var))
        if sse <= chi2.ppf(1.0 - alpha, n - 4):
            return excl, True
        if len(excl) >= max_excl:
            return excl, False
        worst = sol["prns"][int(np.argmax(np.abs(sol["res"]) / np.sqrt(var)))]
        excl.add(int(worst))
        cur = cur[cur.prn != worst]


def skip_of(prns, kinds=("rho", "rhodot", "tdcp")):
    """Exclusion as withheld measurements: the rows stay in the epoch, so the
    filter's receiver-event bookkeeping (resync detection, arcs, TDCP clones)
    sees every channel; removing rows instead broke the resync handling
    (RAIM-INS on ds4 jumped by 680 km at a resync, 2026-12-18)."""
    return {(k, int(p)) for p in prns for k in kinds}


def raim_ins_exclude(filt, t, rows, sats, use, alpha, min_sats=4):
    """Innovation-based FDE on the filter: exclude satellites one at a time by
    their share c_i = nu_i (C^-1 nu)_i of the test statistic until
    nu^T C^-1 nu <= chi^2_dof(1 - alpha). Returns excluded PRNs."""
    excl = set()
    while True:
        if rows.prn.nunique() - len(excl) < min_sats:
            return excl
        info = _dry(filt, t, rows, sats, use, skip=skip_of(excl))
        if info is None or info.dof == 0:
            return excl
        if info.T <= chi2.ppf(1.0 - alpha, info.dof):
            return excl
        share = info.nu * np.linalg.solve(info.S, info.nu)
        by_prn = {}
        for (kind, prn), c in zip(info.labels, share):
            by_prn[prn] = by_prn.get(prn, 0.0) + c
        excl.add(int(max(by_prn, key=by_prn.get)))
