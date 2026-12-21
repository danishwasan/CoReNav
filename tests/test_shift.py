"""Mechanism-shift test on simulated static data (white Gaussian residual model)."""
import glob
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_ekf_consistency as cc                            # noqa: E402
from corenav.detect.shift import ShiftDetector, residual_model_from_cfg, run_detection  # noqa: E402
from corenav.nav import earth                                 # noqa: E402
from corenav.nav.ekf import NavFilter, load_config            # noqa: E402
from corenav.sim import imu                                   # noqa: E402

needs_run = pytest.mark.skipif(not glob.glob(str(cc.RUN / "*.*N")), reason="needs cleanStatic nav file")
TEST_OVERRIDES = {"bias_corr_time_s": 300.0, "odo_noise_std_mps": 0.05}
TAU, TAU_J = 25.0, 35.0


def _scenario(attack=None, prn_attacked=None, duration=40.0, t_on=20.0, rate=2.0, seed=0,
              clip_alpha=None):
    """Static run; attack 'single': one PRN ramps at `rate` m/s from t_on
    (pseudorange, phase and range rate consistently); 'all': every PRN
    (a consistent time push)."""
    from corenav.io.rinex import read_nav
    from corenav.models.gps import Ephemerides
    from corenav.sim import gnss as gsim
    eph = Ephemerides(read_nav(glob.glob(str(cc.RUN / "*.*N"))[0])[0])
    cfg = load_config()
    cfg["measurement"]["rho_gm"] = False             # white residuals, matching the model
    grade = imu.load_grade("scha63t", overrides=TEST_OVERRIDES)
    rng = np.random.default_rng(seed)
    r0 = earth.geodetic_to_ecef(np.deg2rad(30.2875), np.deg2rad(-97.7357), 166.0)
    traj = imu.static_trajectory(r0, duration, t0=cc.T0)
    sens = imu.simulate(traj, grade, seed=seed)
    pr = cfg["process"]
    cb, cd = gsim.simulate_clock(traj.t, rng, pr["clock_bias_psd"], pr["clock_drift_psd"], b0=100.0)
    obs = gsim.simulate_observables(traj, np.arange(0, len(traj.t), 10), cb, cd, eph, cfg, rng)
    if attack:
        dt = np.clip(obs.t - (cc.T0 + t_on), 0, None)
        sel = (obs.prn == prn_attacked) if attack == "single" else np.ones(len(obs), bool)
        sel &= (dt > 0) & (attack != "glitch")
        obs.loc[sel, "rho"] += rate * dt[sel]
        obs.loc[sel, "phi"] += rate * dt[sel]
        obs.loc[sel, "rhodot"] += rate
        if attack == "glitch":                       # one epoch: undeclared slip + Doppler outlier
            g = (obs.prn == prn_attacked) & (np.abs(obs.t - (cc.T0 + t_on)) < 1e-6)
            obs.loc[g, "phi"] += rate
            obs.loc[g, "rhodot"] += 20.0 * rate
    F = NavFilter(grade, cfg)
    F.initialize(traj.t[0], traj.C_b_e[0], np.zeros(3), r0, cb[0], cd[0])
    # Thresholds from 5 clean 60-s seeds (max per-satellite Gamma 12.7, joint
    # 21.2 at kappa0 = 1.5; 2026-12-09), with margin.
    det = ShiftDetector(residual_model_from_cfg(cfg), sens, cfg, W=20, tau0=10.0, tau=TAU,
                        kappa0=1.5, tau_joint=TAU_J, clip_alpha=clip_alpha)
    return run_detection(F, sens, obs, eph, None, det)


@needs_run
def test_clean_run_raises_no_alarm():
    log, glog = _scenario()
    ready = log[log.ready]
    assert len(ready) > 250                                 # after the 10-s warm-up
    assert ready.nA.max() == 0
    assert glog.Gamma.max() < TAU and log.GJ.max() < TAU_J
    # The centred statistic is unbiased under H0: T/dof of the inertial test ~ 1.
    assert 0.8 < (ready["T"] / ready["dof"]).mean() < 1.25


@needs_run
def test_single_satellite_ramp_is_isolated():
    prn = 3
    log, glog = _scenario("single", prn)
    after = glog[glog.t > cc.T0 + 20.0]
    assert after[after.prn == prn].Gamma.max() > TAU
    first = after[(after.prn == prn) & (after.Gamma > TAU)].t.min() - (cc.T0 + 20.0)
    assert first < 2.0                                     # detected within 2 s
    others = glog[(glog.prn != prn)]
    assert others.Gamma.max() < TAU                         # no other satellite flagged
    assert log[log.t > cc.T0 + 22.0].nA.max() == 1


@needs_run
def test_consistent_time_push_on_all_satellites_is_detected():
    log, glog = _scenario("all", rate=2.0)
    before = log[(log.t < cc.T0 + 20.0) & log.ready]
    after = log[log.t > cc.T0 + 20.0]
    assert before.GJ.max() < TAU_J
    assert (after.nA > 0).any()
    first = after[after.nA > 0].t.min() - (cc.T0 + 20.0)
    assert first < 3.0


@needs_run
def test_robust_cusum_ignores_a_one_epoch_glitch_but_not_a_ramp():
    # A slip of 2 m in TDCP and a 40 m/s Doppler outlier on one satellite for one epoch.
    log, glog = _scenario("glitch", 3, rate=2.0)
    assert (log.nA > 0).any()                               # plain CUSUM: alarm
    log, glog = _scenario("glitch", 3, rate=2.0, clip_alpha=1e-3)
    assert log.nA.max() == 0                                # robust CUSUM: none
    log, glog = _scenario("single", 3, clip_alpha=1e-3)
    after = glog[(glog.prn == 3) & (glog.t > cc.T0 + 20.0)]
    assert after.Gamma.max() > TAU
    assert after[after.Gamma > TAU].t.min() - (cc.T0 + 20.0) < 3.0


def _attribution_run(attack, seed=0, rate=2.0, frac=0.5):
    """Static run with a consistent position push (pseudorange, phase, range
    rate) on a fraction of the satellites; returns (attacked set, attribution
    at the first alarm)."""
    from corenav.io.rinex import read_nav
    from corenav.models.gps import Ephemerides
    from corenav.nav.ekf import SensorStream
    from corenav.models import physics
    from corenav.sim import gnss as gsim
    eph = Ephemerides(read_nav(glob.glob(str(cc.RUN / "*.*N"))[0])[0])
    cfg = load_config()
    cfg["measurement"]["rho_gm"] = False
    grade = imu.load_grade("scha63t", overrides=TEST_OVERRIDES)
    rng = np.random.default_rng(seed)
    r0 = earth.geodetic_to_ecef(np.deg2rad(30.2875), np.deg2rad(-97.7357), 166.0)
    traj = imu.static_trajectory(r0, 40.0, t0=cc.T0)
    sens = imu.simulate(traj, grade, seed=seed)
    pr = cfg["process"]
    cb, cd = gsim.simulate_clock(traj.t, rng, pr["clock_bias_psd"], pr["clock_drift_psd"], b0=100.0)
    obs = gsim.simulate_observables(traj, np.arange(0, len(traj.t), 10), cb, cd, eph, cfg, rng)
    prns = sorted(obs.prn.unique())
    hit = set(prns[: int(round(frac * len(prns)))]) if attack == "subset" else set(prns)
    e = earth.C_n_e(*earth.ecef_to_geodetic(r0)[:2]) @ np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    ue = {int(p): float(physics.unit_sat_to_platform(
        r0, physics.satellite_state(eph, p, cc.T0 + 30.0, r0, 0.0)) @ e) for p in hit}
    t_on = cc.T0 + 20.0
    for i, o in enumerate(obs.itertuples()):
        if o.t > t_on and o.prn in hit:
            u = physics.unit_sat_to_platform(r0, physics.satellite_state(eph, o.prn, o.t, r0, 0.0))
            j = obs.index[i]
            obs.loc[j, "rho"] += u @ e * rate * (o.t - t_on)
            obs.loc[j, "phi"] += u @ e * rate * (o.t - t_on)
            obs.loc[j, "rhodot"] += u @ e * rate
    F = NavFilter(grade, cfg)
    F.initialize(traj.t[0], traj.C_b_e[0], np.zeros(3), r0, cb[0], cd[0])
    det = ShiftDetector(residual_model_from_cfg(cfg), sens, cfg, W=20, tau0=10.0, tau=TAU,
                        kappa0=1.5, tau_joint=TAU_J)
    from corenav.detect.shift import JointAttribution
    attr = JointAttribution(det)
    st = SensorStream(sens)
    for t, rows in obs.groupby("t", sort=True):
        if t <= F.t:
            continue
        st.advance(F, t)
        sats = F.satellite_states(t, rows.prn.to_numpy(), eph)
        res = det.step(t, rows, sats)
        S_A, _ = attr.update(res, rows.prn.to_numpy())
        if S_A and det.freeze_at is None:
            det.freeze_at = t
        F.gnss_update(t, rows[~rows.prn.isin(S_A)], sats)
        det.commit(F)
    return set(int(p) for p in hit), ({"ALL"} if attr.all else set(int(p) for p in attr.latched)), ue


@needs_run
def test_attribution_isolates_a_partial_capture():
    # No honest satellite is excluded, and every spoofed satellite whose shift
    # is material (|u.e| > 0.1, i.e. > 4 m after 20 s) is found. A satellite
    # whose line of sight is nearly orthogonal to the push (PRN 13 here,
    # |u.e| = 0.09) is not detectable; b_max covers it.
    hit, found, ue = _attribution_run("subset")
    assert found != {"ALL"} and found <= hit
    assert {p for p in hit if abs(ue[p]) > 0.1} <= found


@needs_run
def test_attribution_keeps_a_full_capture_total():
    hit, found, _ = _attribution_run("all")
    assert found == {"ALL"}
