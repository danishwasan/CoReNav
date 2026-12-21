"""Trusted filter + mechanism-shift test on a real TEXBAT recording.

  python scripts/run_shift_real.py cleanStatic --model flow --h0
  python scripts/run_shift_real.py ds2 --model flow --kappa0 1.5 --tau 25 --tau-joint 35

The IMU and odometer are synthesized at rest at the reference antenna position
(configs/flows.yaml: cleanStatic median SPP), the truth for every static
scenario. For the dynamic ones (cleanDynamic, ds5, ds6) they are synthesized
along the reference trajectory of cleanDynamic (make_reference_traj.py),
which the scenarios replay as the authentic signal, and the cleanDynamic
flows are used (env 1). --h0 disables alarms (tau = inf) to record the attack-free
statistics, from which kappa0 and tau are calibrated (offline CUSUM maxima
over a kappa0 grid). Statistics are reported from --from-file-s on (default
80 s: outside the flows' training window).
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import corenav.paths as _paths  # noqa: E402
from corenav.detect.shift import (FlowResidualModel, ShiftDetector,  # noqa: E402
                                  residual_model_from_cfg, run_detection)
from corenav.io.gnsssdr import read_observables              # noqa: E402
from corenav.io.rinex import SEC_PER_WEEK, read_nav           # noqa: E402
from corenav.models.gps import Ephemerides                    # noqa: E402
from corenav.nav import earth                                 # noqa: E402
from corenav.nav.ekf import NavFilter, load_config            # noqa: E402
from corenav.nav.spp import solve_epoch                       # noqa: E402
from corenav.sim import imu                                   # noqa: E402

OBS = _paths.OBS
FLOW_ROOT = _paths.FLOWS
DYNAMIC = {"cleanDynamic", "ds5", "ds6"}        # replay cleanDynamic; all others cleanStatic
TEST_OVERRIDES = {"bias_corr_time_s": 300.0, "odo_noise_std_mps": 0.05}   # not in the datasheet; values used in the paper (Sec. V-C)


def cusum_max(x, k):
    g = m = 0.0
    for v in x:
        if np.isfinite(v):
            g = max(0.0, g - v - k)
            m = max(m, g)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("--model", choices=["flow", "white"], default="flow")
    ap.add_argument("--h0", action="store_true")
    ap.add_argument("--W", type=int, default=50)
    ap.add_argument("--kappa0", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=25.0)
    ap.add_argument("--tau0", type=float, default=10.0)
    ap.add_argument("--tau-joint", type=float, default=35.0)
    ap.add_argument("--from-file-s", type=float, default=80.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clip-alpha", type=float, default=None,
                    help="robust CUSUM: clip each increment at the chi^2 (1 - alpha) quantile")
    ap.add_argument("--tdcp-lags", action="store_true",
                    help="use the lagged TDCP flow (diagnostic only; see FlowResidualModel)")
    a = ap.parse_args()

    run = OBS / a.recording
    eph_df, iono = read_nav(glob.glob(str(run / "*.*N"))[0])
    eph = Ephemerides(eph_df)
    obs = read_observables(run, int(eph_df.week.iloc[0]))
    off = obs.attrs["trk_time_offset_s"]
    dyn = a.recording in DYNAMIC
    base = "cleanDynamic" if dyn else "cleanStatic"
    rcfg = yaml.safe_load(open(ROOT / "configs/flows.yaml"))["recordings"][base]
    if dyn:
        ref = pd.read_parquet(OBS / base / rcfg["ref_traj"])
        obs = obs[(obs.t >= ref.t.iloc[0]) & (obs.t <= ref.t.iloc[-1])]
    else:
        r_ref = np.array(rcfg["ref_ecef_m"])
    # Start from the first self-consistent SPP epoch (>= 5 satellites, every
    # residual < 100 m): in ds6 the first solvable epoch falls inside a
    # staggered receiver resync, and its fix was 26 km off (2026-12-15).
    t0 = None
    for t, g in obs.groupby("t"):
        s0 = solve_epoch(eph, t, g, iono)
        if s0 is not None and len(s0["res"]) >= 5 and np.max(np.abs(s0["res"])) < 100.0:
            t0 = t
            break
    epochs = np.sort(obs.t.unique())
    grade = imu.load_grade("scha63t", overrides=TEST_OVERRIDES)
    if dyn:
        sel = ref[ref.t >= t0 - 1e-6]
        traj = imu.trajectory_from_positions(sel.t.to_numpy(), sel[["x", "y", "z"]].to_numpy())
    else:
        traj = imu.static_trajectory(r_ref, epochs[-1] - t0, t0=t0)
    sens = imu.simulate(traj, grade, seed=a.seed)
    cfg = load_config()
    cfg["measurement"].update(cfg.get("recordings", {}).get(base, {}))
    filt = NavFilter(grade, cfg)
    filt.initialize(t0, traj.C_b_e[0], traj.v[0], s0["p"], s0["b"], s0["d"])
    rng = np.random.default_rng(a.seed)
    filt.C = earth.so3_exp(-rng.multivariate_normal(np.zeros(3), filt.P[0:3, 0:3])) @ filt.C

    model = (FlowResidualModel(FLOW_ROOT / f"{base}_L5", env=rcfg["env"],
                               model_dirs=None if a.tdcp_lags else {"tdcp": FLOW_ROOT / f"{base}_L0"})
             if a.model == "flow" else residual_model_from_cfg(cfg))
    big = 1e12
    det = ShiftDetector(model, sens, cfg, W=a.W, kappa0=a.kappa0,
                        tau=big if a.h0 else a.tau, tau0=big if a.h0 else a.tau0,
                        tau_joint=big if a.h0 else a.tau_joint, clip_alpha=a.clip_alpha)
    log, glog = run_detection(filt, sens, obs[obs.t > t0], eph, iono, det)
    log["ft"] = (log.t % SEC_PER_WEEK) - off
    glog["ft"] = (glog.t % SEC_PER_WEEK) - off
    tag = f"{a.recording}_{a.model}{'_tdcplags' if a.tdcp_lags and a.model == 'flow' else ''}{'_h0' if a.h0 else ''}"
    log.to_parquet(OBS / a.recording / f"shift_{tag}.parquet")
    glog.to_parquet(OBS / a.recording / f"shift_gamma_{tag}.parquet")
    dl = det.dlog
    dl["ft"] = (dl.t % SEC_PER_WEEK) - off
    dl.to_parquet(OBS / a.recording / f"shift_dec_{tag}.parquet")

    L = log[(log.ft >= a.from_file_s) & log.ready]
    G = glog[glog.ft >= a.from_file_s]
    print(f"{tag}: {len(L)} ready epochs from file {a.from_file_s:.0f} s; detector resets {det.n_resets}")
    print(f"inertial test T/dof: mean {(L['T'] / L['dof']).mean():.2f}, median {(L['T'] / L['dof']).median():.2f}")
    ln = np.sqrt((L.dof / 3).mean())
    # CUSUM increments as used by the detector (clipped when --clip-alpha is set)
    ellJ = (-L["incJ"]).to_numpy()
    for k in (0.5, 1.0, 1.5, 2.0, 3.0):
        ms = max(cusum_max(-g.sort_values("t").inc.to_numpy(), k) for _, g in G.groupby("prn"))
        mj = cusum_max(ellJ, k * ln)
        print(f"  kappa0 {k:3.1f}: max per-satellite Gamma {ms:9.1f}   max joint Gamma {mj:9.1f}")
    if not a.h0:
        A = log[log.nA > 0]
        print("first alarm: " + ("none" if A.empty else f"file {A.ft.iloc[0]:.1f} s, {int(A.nA.iloc[0])} PRN(s)"))


if __name__ == "__main__":
    main()
