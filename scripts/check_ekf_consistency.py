"""Monte Carlo consistency check of the navigation filter Pi.

Simulated drive + simulated IMU/odometry (corenav.sim.imu) + simulated GPS
observables with the filter's own noise model (corenav.sim.gnss). A consistent
filter has an average NEES equal to the error dimension (3 for position,
3 for velocity, 9 for attitude+velocity+position).

Usage: python scripts/check_ekf_consistency.py [n_runs] [duration_s] [mode]
  mode: full (GNSS + IMU + odometry), ins (IMU + odometry only, from the
        initial prior), or handover (GNSS-aided for the first half, then
        IMU + odometry only: the paper's inertial-only reference after k0)
Uses the broadcast ephemerides of the cleanStatic test run (real 2012 orbits).
The bias correlation time (300 s) and odometer noise (0.05 m/s), which the
IMU datasheet does not give, are the values used in the paper.
"""
import glob
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corenav.paths as _paths  # noqa: E402
from corenav.io.rinex import read_nav                       # noqa: E402
from corenav.models.gps import Ephemerides                  # noqa: E402
from corenav.nav import earth                               # noqa: E402
from corenav.nav.ekf import NavFilter, load_config, PHI, V, R  # noqa: E402
from corenav.nav.run import run_filter, truth_interpolator  # noqa: E402
from corenav.sim import gnss as gsim                        # noqa: E402
from corenav.sim import imu                                 # noqa: E402

RUN = _paths.OBS / "cleanStatic_first120s"
T0 = 1705 * 604800.0 + 477940.0
TEST_OVERRIDES = {"bias_corr_time_s": 300.0, "odo_noise_std_mps": 0.05}


def drive(t0, duration):
    """Accelerate, weave, climb, and slow down near Austin (test geometry)."""
    t = np.arange(0.0, duration + 1e-9, 0.1)
    speed = np.clip(t / 20.0, 0, 1) * 15.0
    heading = 0.4 * np.sin(2 * np.pi * t / 60.0) + 0.002 * t
    north = np.cumsum(speed * np.cos(heading)) * 0.1
    east = np.cumsum(speed * np.sin(heading)) * 0.1
    up = 3.0 * np.sin(2 * np.pi * t / 100.0)
    lat0, lon0 = np.deg2rad(30.2875), np.deg2rad(-97.7357)
    r0 = earth.geodetic_to_ecef(lat0, lon0, 166.0)
    r = r0 + np.stack([north, east, -up], 1) @ earth.C_n_e(lat0, lon0).T
    return imu.trajectory_from_positions(t0 + t, r)


def one_run(seed, duration, mode, eph, cfg, grade, gnss_rate=1.0):
    rng = np.random.default_rng(1000 + seed)
    traj = drive(T0, duration)
    sens = imu.simulate(traj, grade, seed=seed)
    pr = cfg["process"]
    cb, cd = gsim.simulate_clock(traj.t, rng, pr["clock_bias_psd"], pr["clock_drift_psd"],
                                 b0=rng.normal(0, 50), d0=rng.normal(0, 5))
    step = int(round(1.0 / (gnss_rate * 0.01)))
    obs = gsim.simulate_observables(traj, np.arange(0, len(traj.t), step), cb, cd, eph, cfg, rng)

    filt = NavFilter(grade, cfg)
    filt.initialize(traj.t[0], traj.C_b_e[0], traj.v[0], traj.r[0], cb[0], cd[0])
    # Start from the truth plus an error drawn from the initial covariance.
    e0 = rng.multivariate_normal(np.zeros(filt.n), filt.P)
    filt.C = earth.so3_exp(-e0[PHI]) @ filt.C
    filt.v = filt.v - e0[V]
    filt.r = filt.r - e0[R]
    filt.ba, filt.bg = -e0[9:12], -e0[12:15]
    filt.ba += sens.bias_f[0]; filt.bg += sens.bias_w[0]   # truth bias - error
    filt.b, filt.d = cb[0] - e0[15], cd[0] - e0[16]
    truth = truth_interpolator(traj)
    if mode == "handover":
        # The paper's use of the inertial-only filter: GNSS-aided until the
        # reference epoch k0 (here half-way), then IMU + odometry only.
        t_h = traj.t[0] + duration / 2.0
        a = run_filter(filt, sens, obs[obs.t <= t_h], eph, truth=truth).assign(phase="gnss")
        b = run_filter(filt, sens, obs[obs.t > t_h], eph, gnss_enabled=False,
                       truth=truth).assign(phase="ins")
        import pandas as pd
        return pd.concat([a, b])
    return run_filter(filt, sens, obs, eph, gnss_enabled=(mode == "full"), truth=truth)


def main(n_runs=20, duration=120.0, mode="full"):
    eph = Ephemerides(read_nav(glob.glob(str(RUN / "*.*N"))[0])[0])
    cfg = load_config()
    grade = imu.load_grade("scha63t", overrides=TEST_OVERRIDES)
    logs = []
    t_start = time.time()
    for s in range(n_runs):
        logs.append(one_run(s, duration, mode, eph, cfg, grade).assign(run=s))
    print(f"{n_runs} runs x {duration:.0f} s ({mode}) in {time.time() - t_start:.0f} s")
    import pandas as pd
    L = pd.concat(logs)
    L = L[L.t > L.t.min() + 10.0]            # skip the first 10 s (initial transient)
    if mode == "handover":
        L = L[L.phase == "ins"]
        print("statistics of the inertial-only phase after GNSS-aided convergence:")
    for name, dim in (("nees_pos", 3), ("nees_vel", 3), ("nees_nav", 9)):
        per_epoch = L.groupby("t")[name].mean()
        lo, hi = stats.chi2.ppf([0.025, 0.975], dim * n_runs) / n_runs
        frac_in = np.mean((per_epoch >= lo) & (per_epoch <= hi))
        print(f"{name}: mean {per_epoch.mean():.2f} (ideal {dim}); "
              f"{100 * frac_in:.0f}% of epochs inside the 95% band [{lo:.2f}, {hi:.2f}]")
    print(f"position error RMS {np.sqrt((L.err_pos**2).mean()):.3f} m, "
          f"max {L.err_pos.max():.3f} m; mean sigma_pos {L.sig_pos.mean():.3f} m")
    if mode == "full":
        T_mean = (L["T"] / L["dof"]).mean()
        print(f"innovation test: mean T/dof {T_mean:.2f} (ideal 1)")
    return L


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 20, float(a[1]) if len(a) > 1 else 120.0, a[2] if len(a) > 2 else "full")
