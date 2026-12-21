"""Tests of the IMU/odometry simulator and the strapdown mechanization.

The grade used here is synthetic test data (overrides of the YAML values), not
a device specification; it never enters the paper.
"""
import numpy as np
import pytest

from corenav.nav import earth
from corenav.nav.ins import mechanize
from corenav.sim import imu

# A point in Austin, TX (roughly where TEXBAT was recorded), 150 m height.
LAT, LON, H = 30.29 * np.pi / 180, -97.74 * np.pi / 180, 150.0
R0 = earth.geodetic_to_ecef(LAT, LON, H)

TEST_OVERRIDES = {   # synthetic values for tests only
    "bias_corr_time_s": 300.0, "odo_noise_std_mps": 0.05,
}


def test_geodetic_roundtrip():
    lat, lon, h = earth.ecef_to_geodetic(R0)
    assert abs(lat - LAT) < 1e-11 and abs(lon - LON) < 1e-11 and abs(h - H) < 1e-4


def test_so3_exp_log_roundtrip():
    rng = np.random.default_rng(0)
    phi = rng.normal(size=(100, 3)) * 0.5
    assert np.allclose(earth.so3_log(earth.so3_exp(phi)), phi, atol=1e-10)


def test_static_ideal_imu_measures_gravity_and_earth_rate():
    traj = imu.static_trajectory(R0, duration=10.0, yaw=0.3)
    f, w = imu.ideal_imu(traj)
    # An IMU at rest senses the reaction to gravity: f_n = -g_n (mostly up;
    # the gravity model also has a ~1e-6 m/s^2 north term at this height).
    C_b_n = earth.euler_to_C_b_n(0.0, 0.0, 0.3)
    assert np.allclose(f @ C_b_n.T, -earth.gravity_ned(LAT, H), atol=1e-9)
    # ...and the Earth rate: north component W cos(lat), down component -W sin(lat).
    w_n = C_b_n @ w[0]
    assert np.allclose(w_n, [earth.OMEGA_IE * np.cos(LAT), 0.0,
                             -earth.OMEGA_IE * np.sin(LAT)], atol=1e-12)


def _driving_trajectory():
    """Synthetic drive: accelerate, turn, climb, and stop (test geometry only)."""
    t = np.arange(0.0, 300.0, 0.1)
    speed = np.clip(t / 20.0, 0, 1) * 15.0 * np.clip((290.0 - t) / 20.0, 0, 1)
    heading = 0.4 * np.sin(2 * np.pi * t / 120.0) + 0.002 * t
    north = np.cumsum(speed * np.cos(heading)) * 0.1
    east = np.cumsum(speed * np.sin(heading)) * 0.1
    up = 5.0 * np.sin(2 * np.pi * t / 200.0)
    lat0, lon0, _ = earth.ecef_to_geodetic(R0)
    ned = np.stack([north, east, -up], 1)
    r = R0 + ned @ earth.C_n_e(lat0, lon0).T
    return imu.trajectory_from_positions(t, r)


def test_mechanization_reproduces_trajectory_from_ideal_imu():
    for traj in (imu.static_trajectory(R0, duration=300.0), _driving_trajectory()):
        f, w = imu.ideal_imu(traj)
        C, v, r = mechanize(traj.t, f, w, traj.C_b_e[0], traj.v[0], traj.r[0])
        assert np.max(np.linalg.norm(r - traj.r, axis=1)) < 1e-3
        assert np.max(np.linalg.norm(v - traj.v, axis=1)) < 1e-5
        att = earth.so3_log(np.einsum("kji,kjl->kil", C, traj.C_b_e))
        assert np.max(np.linalg.norm(att, axis=1)) < 1e-9


def test_attitude_follows_velocity_and_odometer_measures_speed():
    traj = _driving_trajectory()
    speed = np.linalg.norm(traj.v, axis=1)
    h_o = imu.longitudinal_speed(traj)
    moving = speed > 1.0
    # Body x is along the velocity (pitch follows the climb, roll is zero).
    assert np.allclose(h_o[moving], speed[moving], rtol=1e-9)


def test_noise_statistics_match_grade():
    grade = imu.load_grade("scha63t", overrides=TEST_OVERRIDES)
    traj = imu.static_trajectory(R0, duration=200.0)
    f_true, w_true = imu.ideal_imu(traj)
    data = imu.simulate(traj, grade, seed=1)
    dt = data.meta["imu_dt"]
    white_w = data.w - w_true - data.bias_w
    white_f = data.f - f_true - data.bias_f
    assert np.std(white_w) == pytest.approx(grade.gyro_white_std_rtHz / np.sqrt(dt), rel=0.02)
    assert np.std(white_f) == pytest.approx(grade.accel_white_std_rtHz / np.sqrt(dt), rel=0.02)
    # The in-run bias wanders around the turn-on offset by about the instability.
    drift = data.bias_w - data.bias_w.mean(axis=0)
    assert np.max(np.abs(drift)) < 6 * grade.gyro_bias_instab
    assert data.t_odo[1] - data.t_odo[0] == pytest.approx(0.1)
    assert np.allclose(data.odo_true, 0.0)


def test_same_seed_same_data_different_seed_different_data():
    grade = imu.load_grade("scha63t", overrides=TEST_OVERRIDES)
    traj = imu.static_trajectory(R0, duration=5.0)
    a, b, c = (imu.simulate(traj, grade, seed=s) for s in (7, 7, 8))
    assert np.array_equal(a.f, b.f) and not np.array_equal(a.f, c.f)


def test_unverified_grade_is_refused():
    with pytest.raises(ValueError, match="not yet verified"):
        imu.load_grade("consumer")
