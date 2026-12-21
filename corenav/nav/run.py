"""Run a navigation filter over an experiment and log the per-epoch results."""
import numpy as np
import pandas as pd

from .ekf import PHI, R, V, SensorStream


def run_filter(filt, sensors, gnss, eph, iono=None, use=("rho", "rhodot", "tdcp"),
               gnss_enabled=True, odo=True, truth=None, select=None, noise_model=None):
    """Step `filt` through the GNSS epochs of `gnss`.

    sensors: corenav.sim.imu.SensorData (IMU + odometer).
    gnss: DataFrame of observables (columns t, prn, rho, rhodot, phi, lli).
    gnss_enabled=False runs the inertial-only filter (IMU + odometry): the
      GNSS epochs are then only logging instants.
    truth: optional callable t -> (r, v, C) for error and NEES logging.
    select: optional callable (t, rows) -> rows, choosing the satellites used
      at each epoch (e.g. the trusted set).
    noise_model: optional corenav.nav.flow_noise.FlowNoise (flow-based mu_k, R_k).
    Returns a DataFrame with one row per epoch.
    """
    stream = SensorStream(sensors)
    log = []
    for t, rows in gnss.groupby("t", sort=True):
        if t <= filt.t:
            continue
        stream.advance(filt, t, odo=odo)
        info = None
        if gnss_enabled:
            if select is not None:
                rows = select(t, rows)
            sats = filt.satellite_states(t, rows.prn.to_numpy(), eph, iono)
            noise = None
            if noise_model is not None:
                noise = noise_model.prepare(t, list(rows.itertuples()), sats)
            info = filt.gnss_update(t, rows, sats, use=use, noise=noise)
            if noise_model is not None:
                noise_model.record(t, list(rows.itertuples()), filt.last_sats, filt.r, filt.v)
        rec = {"t": t, "x": filt.r[0], "y": filt.r[1], "z": filt.r[2],
               "b": filt.b, "d": filt.d,
               "sig_pos": np.sqrt(np.trace(filt.P[R, R])),
               "nsat": 0 if info is None else len({p for _, p in info.labels}),
               "T": np.nan if info is None else info.T,
               "dof": 0 if info is None else info.dof}
        if truth is not None:
            r_t, v_t, C_t = truth(t)
            phi = _att_error(C_t, filt.C)
            e = np.concatenate([phi, v_t - filt.v, r_t - filt.r])
            idx = np.r_[np.arange(*PHI.indices(99)), np.arange(*V.indices(99)), np.arange(*R.indices(99))]
            Pe = filt.P[np.ix_(idx, idx)]
            rec.update({
                "err_pos": np.linalg.norm(e[6:9]), "err_vel": np.linalg.norm(e[3:6]),
                "err_att_deg": np.rad2deg(np.linalg.norm(phi)),
                "nees_pos": e[6:9] @ np.linalg.solve(filt.P[R, R], e[6:9]),
                "nees_vel": e[3:6] @ np.linalg.solve(filt.P[V, V], e[3:6]),
                "nees_nav": e @ np.linalg.solve(Pe, e),
            })
        log.append(rec)
    return pd.DataFrame(log)


def _att_error(C_true, C_est):
    """phi with C_true = exp([phi x]) C_est."""
    from .earth import so3_log
    return so3_log(C_true @ C_est.T)


def truth_interpolator(traj):
    """t -> (r, v, C) from a corenav.sim.imu.Trajectory (nearest sample)."""
    t = traj.t

    def f(tq):
        k = int(np.clip(np.searchsorted(t, tq - 1e-6), 0, len(t) - 1))
        if k > 0 and abs(t[k - 1] - tq) < abs(t[k] - tq):
            k -= 1
        if abs(t[k] - tq) > 1e-6:
            raise ValueError(f"truth not sampled at t={tq}")
        return traj.r[k], traj.v[k], traj.C_b_e[k]
    return f
