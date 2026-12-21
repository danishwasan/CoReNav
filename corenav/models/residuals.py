"""Residuals r^{iota,s}_k = y^{iota,s}_k - m^iota(x^ref_k, xi^s_k) for training g_theta.

The reference state x^ref has a known antenna position (static recordings) or
a reference trajectory (dynamic ones). The receiver clock bias b_k and drift
d_k are part of x^ref but are not known independently, so they are estimated
per epoch as the weighted common mode of the pseudorange and range-rate
residuals of all satellites above the mask; common-mode errors (identical on
every satellite) are therefore absorbed by the clock, as they are at run time.

The carrier phase enters as the time-differenced carrier phase (TDCP),
  dPhi^s_k = Phi^s_k - Phi^s_{k-1}   (same arc, consecutive epochs),
because the ambiguity is not resolvable with a single L1 receiver (development log,
D1) and the undifferenced phase residual wanders at the cm level over minutes,
which short training windows cannot contain. Differencing removes the
ambiguity; the change of the receiver clock b_k - b_{k-1} is removed as the
per-epoch weighted common mode of the differenced residuals.

C/N0 has m^eta = 0, so its residual is C/N0 itself (dB-Hz).
"""
import numpy as np
import pandas as pd

from ..io.rinex import SEC_PER_WEEK
from . import physics

TYPES = ("rho", "rhodot", "tdcp", "cn0")


def _weights(el):
    s = np.maximum(np.sin(el), 0.1)
    return 1.0 / (1.0 + 1.0 / s**2)


def _wmean(x, w):
    return np.sum(w * x) / np.sum(w)


def raw_residuals(obs, eph, iono, ref_pos, ref_vel=None, el_mask_deg=10.0, env=0):
    """Per-row model residuals at the reference state, before arc/epoch effects.

    obs: output of read_observables. ref_pos(t) -> ECEF position (m); a fixed
    3-vector is accepted for static recordings. ref_vel likewise (zeros if None).
    Returns one row per (epoch, prn) above the mask with columns
    t, t_file, prn, el, az, env, arc, r_rho, r_rhodot, phi_raw, r_cn0, r_lock, b, d.
    """
    if not callable(ref_pos):
        p_fix = np.asarray(ref_pos, float)
        ref_pos = lambda t: p_fix                         # noqa: E731
    if ref_vel is None:
        ref_vel = lambda t: np.zeros(3)                   # noqa: E731
    elif not callable(ref_vel):
        v_fix = np.asarray(ref_vel, float)
        ref_vel = lambda t: v_fix                         # noqa: E731
    mask = np.deg2rad(el_mask_deg)
    offset = obs.attrs.get("trk_time_offset_s", np.nan)

    # Arc id per PRN: a new arc at every lli flag.
    obs = obs.sort_values(["prn", "t"]).copy()
    obs["arc"] = obs.groupby("prn").lli.cumsum().astype(int)
    obs["arc"] = obs.prn * 10000 + obs["arc"]
    obs = obs.sort_values(["t", "prn"])

    out = []
    for t, g in obs.groupby("t"):
        p, v = ref_pos(t), ref_vel(t)
        b = 0.0
        rows = None
        for _ in range(2):                    # clock enters the light time: iterate once
            sats, rows = [], []
            for row in g.itertuples():
                if not np.isfinite(row.rho):
                    continue
                s = physics.satellite_state(eph, row.prn, t, p, b, iono)
                if s is None or s.el < mask:
                    continue
                sats.append(s)
                rows.append(row)
            if len(sats) < 2:
                break
            el = np.array([s.el for s in sats])
            w = _weights(el)
            rr = np.array([r.rho - physics.m_rho(p, 0.0, s) for r, s in zip(rows, sats)])
            b = _wmean(rr, w)
        if len(sats) < 2:
            continue
        rd = np.array([r.rhodot - physics.m_rhodot(p, v, 0.0, s) for r, s in zip(rows, sats)])
        ok = np.isfinite(rd)
        d = _wmean(rd[ok], w[ok]) if ok.sum() >= 2 else np.nan
        for r, s, x_rho, x_rd in zip(rows, sats, rr, rd):
            out.append((t, (t % SEC_PER_WEEK) - offset, r.prn, s.el, s.az, env, r.arc,
                        x_rho - b, x_rd - d, r.phi - physics.m_phi(p, b, s),
                        r.cn0, getattr(r, "lock", np.nan), b, d))
    cols = ["t", "t_file", "prn", "el", "az", "env", "arc",
            "r_rho", "r_rhodot", "phi_raw", "r_cn0", "r_lock", "b", "d"]
    return pd.DataFrame(out, columns=cols)


def tdcp_residuals(df, max_gap_s=0.15, project_los=False, cn0_min=None, lock_min=None):
    """r_tdcp = d(phi_raw) - epoch common mode, for consecutive epochs of one arc.

    phi_raw = Phi - m^Phi(x_ref, b_k) at each epoch, so its first difference is
    dPhi - [m^Phi(x_k) - m^Phi(x_{k-1})] up to the clock change, which is common
    to all satellites and removed here. Rows without a predecessor in the same
    arc (or after a gap) get NaN. Operates only on the rows given.

    project_los (dynamic recordings): the reference displacement between the
    two epochs is not known to the millimetre level of dPhi, so the per-epoch
    weighted LSQ fit of [clock change, displacement] (columns 1 and the ENU
    line of sight) is removed instead of the common mode alone, and each
    residual is studentized by sqrt(1 - h_ss) (h = weighted hat matrix), which
    restores the variance of the measurement noise. Epochs with fewer than 6
    satellites, and rows with h_ss > 0.9, get NaN.

    cn0_min (dB-Hz): rows whose C/N0 is below it (or unknown) get no TDCP and
    are left out of the epoch fit, as at run time (carrier tracking near the
    PLL threshold: cycle slips without a loss-of-lock flag).

    lock_min: rows whose PLL lock indicator (r_lock, minimum over the TDCP
    interval) is below it get no TDCP either (unknown lock passes).
    """
    df = df.sort_values(["arc", "t"]).copy()
    x = df.phi_raw.to_numpy()
    t = df.t.to_numpy()
    arc = df.arc.to_numpy()
    dx = np.full(len(df), np.nan)
    ok = np.zeros(len(df), bool)
    ok[1:] = (arc[1:] == arc[:-1]) & (np.diff(t) <= max_gap_s) & np.isfinite(x[1:]) & np.isfinite(x[:-1])
    if cn0_min is not None:
        ok &= df.r_cn0.to_numpy() >= cn0_min
    if lock_min is not None and "r_lock" in df:
        ok &= ~(df.r_lock.to_numpy() < lock_min)
    dx[ok] = x[1:][ok[1:]] - x[:-1][ok[1:]]
    df["r_tdcp"] = dx
    good = np.isfinite(dx)
    w = np.where(good, _weights(df.el.to_numpy()), 0.0)
    ep = df.t.to_numpy()
    sw = pd.Series(w * np.nan_to_num(dx)).groupby(ep).transform("sum").to_numpy()
    ws = pd.Series(w).groupby(ep).transform("sum").to_numpy()
    nsat = pd.Series(good.astype(int)).groupby(ep).transform("sum").to_numpy()
    if project_los:
        df["r_tdcp"] = _project_los(df, dx, good)
        return df.sort_values(["t", "prn"])
    with np.errstate(invalid="ignore", divide="ignore"):
        df["r_tdcp"] = np.where(good & (nsat >= 2), dx - sw / ws, np.nan)
    return df.sort_values(["t", "prn"])


def _project_los(df, dx, good, min_sats=6, max_lev=0.9):
    out = np.full(len(df), np.nan)
    el, az, ep = df.el.to_numpy(), df.az.to_numpy(), df.t.to_numpy()
    idx = np.nonzero(good)[0]
    order = idx[np.argsort(ep[idx], kind="stable")]
    bounds = np.flatnonzero(np.diff(ep[order])) + 1
    for g in np.split(order, bounds):
        if len(g) < min_sats:
            continue
        G = np.column_stack([np.ones(len(g)), np.cos(el[g]) * np.sin(az[g]),
                             np.cos(el[g]) * np.cos(az[g]), np.sin(el[g])])
        w = _weights(el[g])
        A = np.linalg.inv(G.T @ (w[:, None] * G))
        res = dx[g] - G @ (A @ (G.T @ (w * dx[g])))
        lev = w * np.einsum("ij,jk,ik->i", G, A, G)
        ok = lev <= max_lev
        out[g[ok]] = res[ok] / np.sqrt(1.0 - lev[ok])
    return out


def split(df, t_file_start, t_file_end, project_los=False, cn0_min=None, lock_min=None):
    """Rows with t_file in [start, end); TDCP is differenced inside the split.

    With lock_min, r_rhodot is also removed where the PLL lock indicator is
    below it (the carrier loop that produces the Doppler is not in lock)."""
    part = df[(df.t_file >= t_file_start) & (df.t_file < t_file_end)]
    if lock_min is not None and "r_lock" in part:
        part = part.copy()
        part.loc[part.r_lock < lock_min, "r_rhodot"] = np.nan
    return tdcp_residuals(part, project_los=project_los, cn0_min=cn0_min, lock_min=lock_min)


def add_lags(df, col, L, max_gap_s=0.15):
    """Append the residuals of the same satellite and arc at the previous L epochs.

    Adds columns {col}_lag1..L and {col}_m1..L (1 if the lag exists, else 0;
    missing lags are 0). A lag exists only within the same arc and if each
    step is at most `max_gap_s` long.
    """
    df = df.sort_values(["arc", "t"]).copy()
    x = df[col].to_numpy()
    t = df.t.to_numpy()
    arc = df.arc.to_numpy()
    # Position of each row inside its contiguous run (same arc, no gap).
    brk = np.ones(len(df), bool)
    brk[1:] = (arc[1:] != arc[:-1]) | (np.diff(t) > max_gap_s)
    run_start = np.maximum.accumulate(np.where(brk, np.arange(len(df)), 0))
    pos = np.arange(len(df)) - run_start
    for j in range(1, L + 1):
        ok = pos >= j
        lag = np.zeros(len(df))
        lag[ok] = x[np.nonzero(ok)[0] - j]
        df[f"{col}_lag{j}"] = lag
        df[f"{col}_m{j}"] = ok.astype(float)
    return df.sort_values(["t", "prn"])
