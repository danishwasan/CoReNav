"""Single-epoch least-squares point positioning with the m^iota models.

Used to validate the observation models against GNSS-SDR's own solution,
and as the RAIM-FDE building block. Weights follow the elevation-dependent
variance sigma^2 = a^2 + a^2 / sin^2(el) (RTKLIB's default form).
"""
import numpy as np

from ..models import physics


def solve_epoch(eph, t, obs, iono_coefs=None, x0=None, el_mask_deg=10.0,
                sigma_a=0.3, max_iter=10):
    """Position/clock and velocity/drift from one epoch of observations.

    obs: DataFrame rows of one epoch (columns prn, rho, rhodot).
    Returns dict with p, b, v, d, residuals, prns, el, or None if < 4 satellites.
    """
    p = np.zeros(3) if x0 is None else np.asarray(x0[:3], dtype=float)
    b = 0.0 if x0 is None else float(x0[3])
    mask = np.deg2rad(el_mask_deg)
    for it in range(max_iter):
        H, dy, w, sats, used = [], [], [], [], []
        for row in obs.itertuples():
            if not np.isfinite(row.rho):
                continue
            sat = physics.satellite_state(eph, row.prn, t, p, b, iono_coefs)
            if sat is None:
                continue
            if np.linalg.norm(p) > 6e6 and sat.el < mask:
                continue                      # apply the mask once p is meaningful
            H.append(physics.jac_rho(p, sat))
            dy.append(row.rho - physics.m_rho(p, b, sat))
            se = max(np.sin(sat.el), 0.1) if np.linalg.norm(p) > 6e6 else 1.0
            w.append(1.0 / (sigma_a**2 + sigma_a**2 / se**2))
            sats.append(sat)
            used.append(row)
        if len(H) < 4:
            return None
        H, dy, W = np.array(H), np.array(dy), np.diag(w)
        dx = np.linalg.solve(H.T @ W @ H, H.T @ W @ dy)
        p, b = p + dx[:3], b + dx[3]
        if np.linalg.norm(dx) < 1e-4:
            break
    # Final residuals at the solution.
    res = np.array([r.rho - physics.m_rho(p, b, s) for r, s in zip(used, sats)])
    # Velocity and clock drift from range rates (linear given p).
    Hv, dyv = [], []
    for r, s in zip(used, sats):
        if np.isfinite(r.rhodot):
            Hv.append(physics.jac_rho(p, s))
            dyv.append(r.rhodot - physics.m_rhodot(p, np.zeros(3), 0.0, s))
    v, d = np.full(3, np.nan), np.nan
    if len(Hv) >= 4:
        Hv, dyv = np.array(Hv), np.array(dyv)
        sol = np.linalg.lstsq(Hv, dyv, rcond=None)[0]
        v, d = sol[:3], sol[3]
    return {"p": p, "b": b, "v": v, "d": d, "res": res,
            "prns": [s.prn for s in sats], "el": [s.el for s in sats], "iter": it + 1}
