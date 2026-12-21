"""Tests of the navigation filter Pi (corenav.nav.ekf).

Uses the real broadcast ephemerides of the cleanStatic test run; skipped
when that run is not present. Grade overrides are TEST values only.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_ekf_consistency as cc                            # noqa: E402
from corenav.nav import earth                                 # noqa: E402
from corenav.nav.ekf import NavFilter, SensorStream, load_config  # noqa: E402
from corenav.sim import imu                                   # noqa: E402

HAVE_RUN = bool(glob.glob(str(cc.RUN / "*.*N")))
needs_run = pytest.mark.skipif(not HAVE_RUN, reason="cleanStatic test run not available")


def _grade():
    return imu.load_grade("scha63t", overrides=cc.TEST_OVERRIDES)


def test_noise_free_ins_with_odometer_stays_on_truth():
    traj = cc.drive(cc.T0, 20.0)
    f, w = imu.ideal_imu(traj)
    sens = imu.simulate(traj, _grade(), seed=0)
    sens.f, sens.w, sens.odo = f, w, sens.odo_true.copy()
    cfg = load_config()
    # The test trajectory climbs from standstill (0.19 m/s vertical at ~0 m/s
    # ground speed), which the non-holonomic constraint does not model; this
    # test checks the mechanization and the odometer update only.
    cfg["motion"]["nhc"] = False
    F = NavFilter(_grade(), cfg)
    F.initialize(traj.t[0], traj.C_b_e[0], traj.v[0], traj.r[0], 0.0, 0.0)
    SensorStream(sens).advance(F, traj.t[-1], odo=True)
    assert np.linalg.norm(F.r - traj.r[-1]) < 1e-5
    assert np.linalg.norm(F.v - traj.v[-1]) < 1e-6


def test_nhc_jacobian_matches_finite_difference():
    """Rows of NavFilter.nhc_update: d(e_j^T C^T v)/d(phi) = e_j^T C^T [v x] for
    C_true = exp([phi x]) C_est (the same form as the odometer row)."""
    rng = np.random.default_rng(1)
    C = earth.so3_exp(rng.normal(size=3))
    v = rng.normal(size=3) * 10
    for col in (1, 2):
        analytic = C[:, col] @ earth.skew(v)
        numeric = [((earth.so3_exp(1e-6 * np.eye(3)[i]) @ C)[:, col] @ v - C[:, col] @ v) / 1e-6
                   for i in range(3)]
        assert np.allclose(analytic, numeric, atol=1e-4)


def test_odometer_jacobian_matches_finite_difference():
    rng = np.random.default_rng(0)
    C = earth.so3_exp(rng.normal(size=3))
    v = rng.normal(size=3) * 10
    analytic = C[:, 0] @ earth.skew(v)
    numeric = [(( earth.so3_exp(1e-6 * np.eye(3)[i]) @ C)[:, 0] @ v - C[:, 0] @ v) / 1e-6
               for i in range(3)]
    assert np.allclose(analytic, numeric, atol=1e-5)


def test_tdcp_row_matches_finite_difference_of_both_epochs():
    """The TDCP row of H is d h / d(dr_k, db_k, dr_c, db_c) with dx = truth - estimate."""
    import glob as _g
    from corenav.io.rinex import read_nav
    from corenav.models import physics
    from corenav.models.gps import Ephemerides
    from corenav.nav import ekf
    eph_df, _ = read_nav(_g.glob(str(Path(cc.RUN).expanduser() / "*.*N"))[0])
    eph = Ephemerides(eph_df)
    cfg = load_config()
    F = NavFilter(_grade(), cfg)
    r0 = np.array([-741991.0, -5462228.7, 3198020.5])
    F.initialize(cc.T0, np.eye(3), np.zeros(3), r0, 10.0, 0.0)
    prn = eph.prns[0]
    sats0 = {p: s for p in eph.prns if (s := physics.satellite_state(eph, p, cc.T0, r0, 10.0)) and s.el > 0.3}
    prn = next(iter(sats0))
    obs0 = pd.DataFrame({"prn": [prn], "rho": [np.nan], "rhodot": [np.nan], "phi": [123.0], "lli": [0]})
    F.gnss_update(cc.T0, obs0, sats0, use=("tdcp",))     # sets the clone and prev phase
    F.r = F.r + np.array([3.0, -2.0, 1.0]); F.b += 5.0     # move the current state
    t1 = cc.T0 + 0.1
    sats1 = {prn: physics.satellite_state(eph, prn, t1, F.r, F.b)}
    obs1 = obs0.assign(phi=[124.0])
    G = F.copy()
    info = G.gnss_update(t1, obs1, sats1, use=("tdcp",), gate=lambda i: False)
    Hrow = info.H[0]
    def h(r, b, rc, bc):
        return physics.m_phi(r, b, sats1[prn]) - physics.m_phi(rc, bc, F.prev[prn][1])
    base = h(F.r, F.b, F.r_c, F.b_c)
    eps = 1e-3
    num = np.zeros(ekf.N_STATE)
    for i in range(3):
        e = np.eye(3)[i] * eps
        num[6 + i] = (h(F.r + e, F.b, F.r_c, F.b_c) - base) / eps
        num[17 + i] = (h(F.r, F.b, F.r_c + e, F.b_c) - base) / eps
    num[ekf.CB] = (h(F.r, F.b + eps, F.r_c, F.b_c) - base) / eps
    num[ekf.CLB] = (h(F.r, F.b, F.r_c, F.b_c + eps) - base) / eps
    assert np.allclose(Hrow, num, atol=1e-6)
    assert np.isclose(info.h[0], base) and np.isclose(info.z[0], 1.0)


def test_covariance_propagation_tracks_a_tilt_error():
    """With P = e e^T and no process noise, P must follow the true error."""
    traj = cc.drive(cc.T0, 20.0)
    f, w = imu.ideal_imu(traj)
    g = _grade()
    for k in ("gyro_white_std_rtHz", "accel_white_std_rtHz", "gyro_bias_instab", "accel_bias_instab"):
        setattr(g, k, 0.0)
    cfg = load_config()
    cfg["process"].update(clock_bias_psd=0.0, clock_drift_psd=0.0)
    sens = imu.simulate(traj, _grade(), seed=0)
    sens.f, sens.w = f, w
    F = NavFilter(g, cfg)
    F.initialize(traj.t[0], traj.C_b_e[0], traj.v[0], traj.r[0], 0.0, 0.0)
    lat, lon, _ = earth.ecef_to_geodetic(traj.r[0])
    e_att = earth.C_n_e(lat, lon) @ np.deg2rad([1.0, 0.0, 0.0])
    F.C = earth.so3_exp(-e_att) @ F.C
    F.P = np.zeros_like(F.P)
    F.P[0:3, 0:3] = np.outer(e_att, e_att)
    SensorStream(sens).advance(F, traj.t[-1], odo=False)
    err_v = traj.v[-1] - F.v
    # Linear vs nonlinear: agreement to second order in the 1-deg tilt (~0.03 m/s).
    assert np.allclose(np.sqrt(np.diag(F.P[3:6, 3:6])), np.abs(err_v), rtol=0.02, atol=0.05)


@needs_run
@pytest.mark.parametrize("mode", ["full", "handover"])
def test_monte_carlo_consistency(mode):
    from corenav.io.rinex import read_nav
    from corenav.models.gps import Ephemerides
    eph = Ephemerides(read_nav(glob.glob(str(cc.RUN / "*.*N"))[0])[0])
    cfg, g = load_config(), _grade()
    L = pd.concat([cc.one_run(s, 60.0, mode, eph, cfg, g).assign(run=s) for s in range(10)])
    L = L[L.t > L.t.min() + 10.0]
    if mode == "handover":
        L = L[L.phase == "ins"]
    # Mean NEES of 10 runs: chi2(30)/10 has a 99% interval of about [1.5, 5.0].
    assert 1.5 < L.nees_pos.mean() < 5.0
    assert 1.5 < L.nees_vel.mean() < 5.0
    if mode == "full":
        assert 0.8 < (L["T"] / L["dof"]).mean() < 1.2


def _sim_static_obs(eph, cfg, duration=30.0, seed=0, clock_jump=0.0, t_jump=None):
    """Static scenario; `clock_jump` (m) is a physical jump of the true receiver
    clock at t_jump, so it also moves the time at which the satellite geometry
    is evaluated (t_true = t_rx - b/c), as in a real receiver time re-sync."""
    rng = np.random.default_rng(seed)
    r0 = earth.geodetic_to_ecef(np.deg2rad(30.2875), np.deg2rad(-97.7357), 166.0)
    traj = imu.static_trajectory(r0, duration, t0=cc.T0)
    sens = imu.simulate(traj, _grade(), seed=seed)
    from corenav.sim import gnss as gsim
    pr = cfg["process"]
    cb, cd = gsim.simulate_clock(traj.t, rng, pr["clock_bias_psd"], pr["clock_drift_psd"], b0=100.0)
    if clock_jump:
        cb = cb + clock_jump * (traj.t >= t_jump - 1e-6)
    obs = gsim.simulate_observables(traj, np.arange(0, len(traj.t), 10), cb, cd, eph, cfg, rng)
    F = NavFilter(_grade(), cfg)
    F.initialize(traj.t[0], traj.C_b_e[0], np.zeros(3), r0, cb[0], cd[0])
    return traj, sens, obs, F


@needs_run
def test_receiver_resync_is_absorbed_but_a_silent_time_jump_is_not():
    """A clock reset is accepted only as a receiver event (gap + all arcs restart).

    The same common-mode jump without that event is what a consistent time push
    looks like; it must reach the innovation test instead of being absorbed.
    """
    from corenav.io.rinex import read_nav
    from corenav.models.gps import Ephemerides
    from corenav.nav.run import run_filter, truth_interpolator
    eph = Ephemerides(read_nav(glob.glob(str(cc.RUN / "*.*N"))[0])[0])
    cfg = load_config()
    jump = 0.08 * 299792458.0                     # 80 ms, as seen in GNSS-SDR output
    t_j = cc.T0 + 15.0

    # (a) receiver resync: 0.3-s gap, then all channels restart with the jump.
    traj, sens, obs, F = _sim_static_obs(eph, cfg, clock_jump=jump, t_jump=t_j)
    obs = obs[(obs.t <= t_j - 0.3 + 1e-6) | (obs.t >= t_j - 1e-6)].copy()
    first = np.abs(obs.t - t_j) < 1e-6
    obs.loc[first, "lli"] = 1
    L = run_filter(F, sens, obs, eph, truth=truth_interpolator(traj))
    assert len(getattr(F, "resync_events", [])) == 1
    # Consistent after the resync: error within 3x the filter's own 3-D sigma.
    assert L.err_pos.iloc[-1] < 3.0 * L.sig_pos.iloc[-1]
    assert (L["T"] / L["dof"]).iloc[-50:].mean() < 2.0

    # (b) the same jump with no gap and no arc restart: no resync, test fires.
    traj, sens, obs, F = _sim_static_obs(eph, cfg, clock_jump=jump, t_jump=t_j)
    L = run_filter(F, sens, obs, eph, truth=truth_interpolator(traj))
    assert not getattr(F, "resync_events", [])
    T_at_jump = (L["T"] / L["dof"])[np.abs(L.t - t_j) < 1e-6].iloc[0]
    assert T_at_jump > 1e6

