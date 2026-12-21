"""Reference trajectory of a dynamic clean recording, for residuals and the IMU.

  python scripts/make_reference_traj.py [recording]      (default cleanDynamic)

TEXBAT publishes no ground truth for the dynamic recordings, so the reference
is built from the clean recording itself, in a way that keeps the residuals of
the flow training free of the noise they are meant to describe:

  screen  : carrier phase is not used below the C/N0 floor or the PLL lock
            floor, Doppler not below the lock floor (configs/flows.yaml), as in
            training and at run time;
  steps   : the displacement between consecutive epochs from the time-
            differenced carrier phase (weighted LSQ for [dr, d(clock)] over all
            satellites of the same arc, 5-sigma outlier rejection with the
            TDCP sigma of the recording; with only 4 satellites the step is
            exactly determined and rests on the screen and the smoother's
            innovation gate), with its LSQ covariance; and the
            Doppler velocity of each epoch (weighted LSQ for [v, drift] over
            the screened satellites, 5-sigma rejection);
  shape   : fixed-interval (RTS) smoother with a constant-acceleration model
            (position, velocity, acceleration; white jerk of PSD Q_JERK). A
            TDCP step enters as p_k - p_(k-1) = v_k dt - a_k dt^2 / 2; the
            Doppler velocity enters only where no TDCP step exists (observables
            gaps, fewer than 4 satellites), so the Doppler residuals of the
            flow training do not absorb their own noise. Steps and velocities
            whose normalised innovation exceeds the chi^2_3 0.999 quantile are
            rejected. The smoother keeps the accelerations of the reference,
            and hence of the synthesized IMU, physical where the carrier
            phase is lost (the previous Doppler-difference steps gave 15-45
            m/s^2 while the car stopped at file 56-67 s);
  anchor  : one constant ECEF offset = median over all epochs of
            (SPP position - smoothed shape), the analogue of the median SPP
            position used for the static recording;
  velocity: the smoothed velocity.

The pseudorange residuals at this reference contain its absolute error
(decimetres, constant) and the shape drift (random walk of the TDCP steps);
both are reported, the drift also on cleanStatic where the truth is fixed.
The TDCP residuals do not depend on the reference steps: for dynamic
recordings residuals.tdcp_residuals projects out the per-epoch displacement.

Writes <recording>/reference_traj.parquet: t, ft, x, y, z, vx, vy, vz, src
(src = 'tdcp' or 'doppler' for the step ending at that epoch).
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
from corenav.io.gnsssdr import read_observables              # noqa: E402
from corenav.io.rinex import SEC_PER_WEEK, read_nav           # noqa: E402
from corenav.models import physics                            # noqa: E402
from corenav.models.gps import Ephemerides                    # noqa: E402
from corenav.nav.spp import solve_epoch                       # noqa: E402

OBS = _paths.OBS
MAX_GAP = 0.15              # s
Q_JERK = 2.0                # m^2/s^5, white-jerk PSD of the smoother (road vehicle)
SIG_DOP_FLOOR = 0.05        # m/s, floor of the Doppler-velocity sigma per axis
CHI2_3_999 = 16.27


def _w(el):
    s = max(np.sin(el), 0.1)
    return 1.0 / (1.0 + 1.0 / s**2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", nargs="?", default="cleanDynamic")
    a = ap.parse_args()
    run = OBS / a.recording
    cfg = yaml.safe_load(open(ROOT / "configs/flows.yaml"))
    mask = np.deg2rad(cfg["residuals"]["el_mask_deg"])
    eph_df, iono = read_nav(glob.glob(str(run / "*.*N"))[0])
    eph = Ephemerides(eph_df)
    obs = read_observables(run, int(eph_df.week.iloc[0]))
    off = obs.attrs["trk_time_offset_s"]
    ecfg = yaml.safe_load(open(ROOT / "configs/ekf.yaml"))
    meas = dict(ecfg["measurement"], **ecfg.get("recordings", {}).get(a.recording, {}))
    sig_tdcp, sig_rd = meas["tdcp_sigma_a_m"], meas["rhodot_sigma_a_mps"]
    lock_min = cfg["residuals"].get("carrier_lock_min", -np.inf)
    cn0_min = cfg["residuals"].get("tdcp_cn0_min_dbhz", -np.inf)
    bad_lock = (obs.lock < lock_min).to_numpy()
    obs.loc[bad_lock | ~(obs.cn0 >= cn0_min).to_numpy(), "phi"] = np.nan
    obs.loc[bad_lock, "rhodot"] = np.nan
    print(f"screen: phase removed {np.mean(~np.isfinite(obs.phi)):.3f}, Doppler {np.mean(bad_lock):.3f}; "
          f"sigma TDCP {sig_tdcp} m, Doppler {sig_rd} m/s")
    obs = obs.sort_values(["prn", "t"]).copy()
    obs["arc"] = obs.prn * 10000 + obs.groupby("prn").lli.cumsum().astype(int)
    obs = obs.sort_values(["t", "prn"])

    # 1. SPP position, clock and Doppler velocity per epoch.
    spp, x0 = {}, None
    groups = {t: g for t, g in obs.groupby("t")}
    for t, g in groups.items():
        s = solve_epoch(eph, t, g, iono, x0=x0)
        if s is not None and np.all(np.isfinite(s["v"])):
            spp[t] = s
            x0 = np.r_[s["p"], s["b"]]
    ts = np.array(sorted(spp))
    print(f"{a.recording}: {len(ts)} SPP epochs, file {ts[0] % SEC_PER_WEEK - off:.1f}-"
          f"{ts[-1] % SEC_PER_WEEK - off:.1f} s")

    # 2. Steps: TDCP displacement (with covariance) and Doppler velocity per epoch.
    K = len(ts)
    steps = [None] * K                       # (dr, cov)
    dops = [None] * K                        # (v, cov)
    n_rej = 0
    prev_sats = None
    anchor = spp[ts[0]]["p"]
    r_lin = np.zeros(3)                      # linearisation point of the chain (relative)
    for k in range(K):
        t = ts[k]
        g = groups[t]
        dt = t - ts[k - 1] if k else 0.0
        v_spp = spp[t]["v"]
        p_guess = r_lin + v_spp * dt
        sats = {}
        for o in g.itertuples():
            st = physics.satellite_state(eph, o.prn, t, anchor + p_guess, spp[t]["b"], iono)
            if st is not None and st.el >= mask:
                sats[o.prn] = (st, o)
        # Doppler velocity
        use = [p for p in sats if np.isfinite(sats[p][1].rhodot)]
        while len(use) >= 5:
            H, z, w = [], [], []
            for p in use:
                st, o = sats[p]
                pk = anchor + p_guess
                h0 = physics.m_rhodot(pk, np.zeros(3), 0.0, st)
                H.append([physics.m_rhodot(pk, np.eye(3)[i], 0.0, st) - h0 for i in range(3)] + [1.0])
                z.append(o.rhodot - h0)
                w.append(_w(st.el))
            H, z, w = np.array(H), np.array(z), np.array(w)
            N = H.T @ (w[:, None] * H)
            x = np.linalg.solve(N, H.T @ (w * z))
            res = (z - H @ x) * np.sqrt(w)
            j = int(np.argmax(np.abs(res)))
            if abs(res[j]) > 5 * sig_rd:
                use.pop(j)
                continue
            C = sig_rd ** 2 * np.linalg.inv(N)[:3, :3] + SIG_DOP_FLOOR ** 2 * np.eye(3)
            dops[k] = (x[:3], C)
            break
        # TDCP step
        if k and dt <= MAX_GAP and prev_sats is not None:
            common = [p for p in sats if p in prev_sats and sats[p][1].arc == prev_sats[p][1].arc
                      and sats[p][1].lli == 0 and np.isfinite(sats[p][1].phi)
                      and np.isfinite(prev_sats[p][1].phi)]
            dr = p_guess - r_lin
            ok = False
            for _ in range(2):                                   # Gauss-Newton on dr
                use = list(common)
                while len(use) >= 4:
                    H, z, w = [], [], []
                    for p in use:
                        s1, o1 = sats[p]
                        s0, o0 = prev_sats[p]
                        pk = anchor + r_lin + dr
                        pk0 = anchor + r_lin
                        z.append((o1.phi - o0.phi) - (physics.m_phi(pk, 0.0, s1)
                                                      - physics.m_phi(pk0, 0.0, s0)))
                        H.append(physics.jac_rho(pk, s1))
                        w.append(_w(s1.el))
                    H, z, w = np.array(H), np.array(z), np.array(w)
                    N = H.T @ (w[:, None] * H)
                    x = np.linalg.solve(N, H.T @ (w * z))
                    res = (z - H @ x) * np.sqrt(w)
                    j = int(np.argmax(np.abs(res)))
                    if len(use) >= 5 and abs(res[j]) > 5 * sig_tdcp:   # sqrt(w) e has std sigma_a
                        use.pop(j)
                        n_rej += 1
                        continue
                    break
                if len(use) < 4:
                    ok = False
                    break
                dr = dr + x[:3]
                ok = True
            if ok:
                steps[k] = (dr, sig_tdcp ** 2 * np.linalg.inv(N)[:3, :3])
        if k:
            r_lin = r_lin + (steps[k][0] if steps[k] is not None else
                             (0.5 * (v_spp + spp[ts[k - 1]]["v"]) * dt))
        prev_sats = sats

    # 3. Shape: Kalman filter + RTS smoother on x = [p, v, a] (relative to the anchor).
    I3, Z3 = np.eye(3), np.zeros((3, 3))
    x = np.zeros(9)
    x[3:6] = dops[0][0] if dops[0] is not None else spp[ts[0]]["v"]
    P = np.diag([1e-6] * 3 + [1.0] * 3 + [4.0] * 3)
    xs_f, Ps_f, xs_p, Ps_p, Fs = [], [], [], [], []
    src = np.array(["start"] * K, dtype=object)
    n_gate = {"tdcp": 0, "doppler": 0}
    for k in range(K):
        if k:
            dt = ts[k] - ts[k - 1]
            F = np.block([[I3, dt * I3, 0.5 * dt**2 * I3], [Z3, I3, dt * I3], [Z3, Z3, I3]])
            q = Q_JERK * np.array([[dt**5 / 20, dt**4 / 8, dt**3 / 6],
                                   [dt**4 / 8, dt**3 / 3, dt**2 / 2],
                                   [dt**3 / 6, dt**2 / 2, dt]])
            x, P = F @ x, F @ P @ F.T + np.kron(q, I3)
        else:
            F = np.eye(9)
        Fs.append(F); xs_p.append(x.copy()); Ps_p.append(P.copy())
        meas_k = []
        if k and steps[k] is not None:
            # exact for constant acceleration over the step; the white-jerk
            # remainder (~Q_JERK^0.5 dt^2.5 / 6) is added to R
            meas_k.append(("tdcp", steps[k][0],
                           steps[k][1] + (np.sqrt(Q_JERK) * dt**2.5 / 6) ** 2 * I3,
                           np.hstack([Z3, dt * I3, -0.5 * dt**2 * I3])))
        elif dops[k] is not None:
            meas_k.append(("doppler", dops[k][0], dops[k][1], np.hstack([Z3, I3, Z3])))
        for kind, z, R, H in meas_k:
            nu = z - H @ x
            S = H @ P @ H.T + R
            if nu @ np.linalg.solve(S, nu) > CHI2_3_999:
                n_gate[kind] += 1
                continue
            G = P @ H.T @ np.linalg.inv(S)
            x = x + G @ nu
            P = (np.eye(9) - G @ H) @ P
            P = 0.5 * (P + P.T)
            src[k] = kind
        xs_f.append(x.copy()); Ps_f.append(P.copy())
    xs = [None] * K
    xs[-1] = xs_f[-1]
    Ps = Ps_f[-1]
    for k in range(K - 2, -1, -1):
        A = Ps_f[k] @ Fs[k + 1].T @ np.linalg.inv(Ps_p[k + 1])
        xs[k] = xs_f[k] + A @ (xs[k + 1] - xs_p[k + 1])
    xs = np.array(xs)
    r = xs[:, :3]

    # 4. Anchor and velocity.
    Pspp = np.array([spp[t]["p"] for t in ts])
    anchor = np.median(Pspp - r, axis=0)
    pos = r + anchor
    vel = xs[:, 3:6]
    acc = np.linalg.norm(xs[:, 6:9], axis=1)
    print(f"smoother: gated tdcp {n_gate['tdcp']}, doppler {n_gate['doppler']}; "
          f"|a| median {np.median(acc):.2f}, 99.9% {np.percentile(acc, 99.9):.2f}, max {acc.max():.2f} m/s^2")
    P = Pspp
    d = P - pos
    ft = ts % SEC_PER_WEEK - off
    df = pd.DataFrame({"t": ts, "ft": ft, "x": pos[:, 0], "y": pos[:, 1], "z": pos[:, 2],
                       "vx": vel[:, 0], "vy": vel[:, 1], "vz": vel[:, 2], "src": src})
    df.to_parquet(run / "reference_traj.parquet")

    # 5. Report: closure against SPP (in local ENU) by 50-s blocks, and step sources.
    lat = np.arctan2(anchor[2], np.hypot(anchor[0], anchor[1]))
    lon = np.arctan2(anchor[1], anchor[0])
    E = np.array([-np.sin(lon), np.cos(lon), 0])
    N = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
    U = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    enu = d @ np.vstack([E, N, U]).T
    vd = np.array([spp[t]["v"] for t in ts]) - vel
    print(f"steps: tdcp {np.sum(src == 'tdcp')}, doppler {np.sum(src == 'doppler')}, "
          f"rejected TDCP rows {n_rej}")
    print("SPP - reference (m), median E/N/U and Doppler v - reference v (m/s) rms, by 50-s block:")
    for b0 in np.arange(np.floor(ft.min() / 50) * 50, ft.max(), 50):
        m = (ft >= b0) & (ft < b0 + 50)
        if m.sum() > 10:
            print(f"  {b0:5.0f}-{b0 + 50:5.0f}: dE {np.median(enu[m, 0]):6.2f} dN {np.median(enu[m, 1]):6.2f} "
                  f"dU {np.median(enu[m, 2]):6.2f}   |dv| rms {np.sqrt(np.mean(np.sum(vd[m]**2, 1))):.3f}")
    sp = np.linalg.norm(vel, axis=1)
    print(f"speed: median {np.median(sp):.2f} m/s, max {sp.max():.2f} m/s")
    print(f"wrote {run / 'reference_traj.parquet'}")


if __name__ == "__main__":
    main()
