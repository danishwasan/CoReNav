"""Run the navigation filter Pi on real TEXBAT static observables.

The IMU and odometer are synthesized at rest at a reference position (TEXBAT
has no inertial data). Until the antenna position is fixed from the full
clean recording, the reference is the mean SPP solution of this run, so the
position error printed here is relative to that mean.

Usage: python scripts/run_real_static.py [run_dir] [grade] [seed]
"""
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corenav.io.gnsssdr import read_observables              # noqa: E402
from corenav.io.rinex import read_nav                         # noqa: E402
from corenav.models.gps import Ephemerides                    # noqa: E402
from corenav.nav import earth                                 # noqa: E402
from corenav.nav.ekf import NavFilter, load_config            # noqa: E402
from corenav.nav.run import run_filter                        # noqa: E402
from corenav.nav.spp import solve_epoch                       # noqa: E402
from corenav.sim import imu                                   # noqa: E402

TEST_OVERRIDES = {"bias_corr_time_s": 300.0, "odo_noise_std_mps": 0.05}   # not in the datasheet; values used in the paper (Sec. V-C)


def main(run_dir="~/Datasets/TEXBAT_obs/cleanStatic_first120s", grade_name="scha63t", seed=0,
         flow_dir=None, t_file_from=None):
    run_dir = Path(run_dir).expanduser()
    eph_df, iono = read_nav(glob.glob(str(run_dir / "*.*N"))[0])
    eph = Ephemerides(eph_df)
    obs = read_observables(run_dir, int(eph_df.week.iloc[0]))
    epochs = sorted(obs.t.unique())

    # Reference position and initial clock from SPP.
    sols = {}
    for t, g in obs.groupby("t"):
        s = solve_epoch(eph, t, g, iono)
        if s is not None:
            sols[t] = s
    P = np.array([s["p"] for s in sols.values()])
    r_ref = np.median(P, axis=0)
    t0 = min(sols)
    print(f"{len(epochs)} epochs, {len(sols)} with SPP; reference = median SPP position")

    grade = imu.load_grade(grade_name, overrides=TEST_OVERRIDES)
    duration = epochs[-1] - t0
    traj = imu.static_trajectory(r_ref, duration, t0=t0)
    sens = imu.simulate(traj, grade, seed=seed)

    cfg = load_config()
    filt = NavFilter(grade, cfg)
    s0 = sols[t0]
    rng = np.random.default_rng(seed)
    filt.initialize(t0, traj.C_b_e[0], np.zeros(3), s0["p"], s0["b"], s0["d"])
    # Initial attitude error drawn from the initial covariance; biases from the prior.
    filt.C = earth.so3_exp(-rng.multivariate_normal(np.zeros(3), filt.P[0:3, 0:3])) @ filt.C

    def truth(t):
        return r_ref, np.zeros(3), traj.C_b_e[0]

    noise_model = None
    if flow_dir is not None:
        from corenav.nav.flow_noise import FlowNoise                 # noqa: E402
        noise_model = FlowNoise(flow_dir)
        print(f"measurement noise: flows from {flow_dir}")
    L = run_filter(filt, sens, obs[obs.t > t0], eph, iono, truth=truth, noise_model=noise_model)
    if t_file_from is not None:            # restrict the statistics to a file-time window
        off = obs.attrs["trk_time_offset_s"]
        from corenav.io.rinex import SEC_PER_WEEK                     # noqa: E402
        L = L[(L.t % SEC_PER_WEEK) - off >= t_file_from].reset_index(drop=True)
    lat, lon, _ = earth.ecef_to_geodetic(r_ref)
    R = earth.C_n_e(lat, lon)
    ned = (L[["x", "y", "z"]].to_numpy() - r_ref) @ R
    Ls = L[L.t > t0 + 5.0]
    ned_s = ned[L.t.to_numpy() > t0 + 5.0]
    print(f"filter epochs {len(L)}; after 5 s: position std N/E/D {ned_s.std(0).round(3)} m, "
          f"mean offset {ned_s.mean(0).round(2)} m (vs median SPP)")
    print(f"mean sigma_pos {Ls.sig_pos.mean():.3f} m; satellites {Ls.nsat.min()}-{Ls.nsat.max()}")
    print(f"innovation test T/dof: mean {(Ls['T'] / Ls['dof']).mean():.2f}, "
          f"median {(Ls['T'] / Ls['dof']).median():.2f} (1 if R matches the real errors)")
    from scipy.stats import chi2                                      # noqa: E402
    ok = Ls.dof > 0
    exc = (Ls["T"][ok] > chi2.ppf(0.999, Ls.dof[ok])).mean()
    print(f"epochs with T > chi2_0.999(dof): {100 * exc:.2f}% (0.1% if consistent)")
    print(f"3-D scatter {np.sqrt((ned_s.std(0) ** 2).sum()):.3f} m vs mean sigma_pos {Ls.sig_pos.mean():.3f} m")
    print(f"clock drift d: {Ls.d.mean():.3f} m/s")
    return L


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", default="~/Datasets/TEXBAT_obs/cleanStatic_first120s")
    ap.add_argument("--grade", default="scha63t")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flows", default=None, help="directory of trained flows (else white R)")
    ap.add_argument("--from-file-s", type=float, default=None,
                    help="report statistics only from this file time on (e.g. the flows' test window)")
    a = ap.parse_args()
    main(a.run_dir, a.grade, a.seed, a.flows, a.from_file_s)
