"""Tests of the GPS orbit/clock/atmosphere models, m^iota, the SPP solver, and
the GNSS-SDR readers. The last two tests use the 2026-12-08 cleanStatic test
run and are skipped when it is not present."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from corenav.io.rinex import C, read_nav, read_obs
from corenav.models import gps, physics
from corenav.models.gps import Ephemerides
from corenav.nav import earth
from corenav.nav.spp import solve_epoch

RUN = Path.home() / "Datasets/TEXBAT_obs/cleanStatic_first120s"
HAVE_RUN = bool(glob.glob(str(RUN / "*.*N")))

# PRN 3 broadcast ephemeris decoded from TEXBAT cleanStatic (GPS week 1705).
EPH_G03 = dict(
    prn=3, toc=1705 * 604800.0 + 482400.0, af0=1.01522076875e-04, af1=5.11590769747e-12, af2=0.0,
    iode=38.0, crs=-91.25, delta_n=5.65380693232e-09, m0=-0.108693942853,
    cuc=-4.59328293800e-06, e=1.58267392544e-02, cus=5.30853867531e-06, sqrt_a=5153.73713684,
    toe=482400.0, cic=-1.17346644402e-07, omega0=1.98681761424, cis=1.73225998878e-07,
    i0=0.931920543306, crc=260.65625, omega=1.23264702744, omega_dot=-9.09180728170e-09,
    idot=-5.29664919813e-10, l2_codes=1.0, week=1705.0, l2p_flag=1.0,
    sv_accuracy=0.0, health=0.0, tgd=-4.65661287308e-09, iodc=38.0,
    t_transmit=477918.0, fit_interval=0.0)
AUSTIN = earth.geodetic_to_ecef(np.deg2rad(30.2875), np.deg2rad(-97.7357), 166.0)
T0 = 1705 * 604800.0 + 477940.0


def test_orbit_radius_and_speed_are_gps_like():
    e = pd.Series(EPH_G03)
    p, v, dt, ddt = gps.sat_state(e, T0)
    assert 26.0e6 < np.linalg.norm(p) < 27.2e6          # GPS orbit radius
    assert 2.5e3 < np.linalg.norm(v) < 4.0e3             # ECEF speed
    assert abs(dt) < 1e-3 and abs(ddt) < 1e-9


def test_light_time_and_sagnac_are_consistent():
    eph = Ephemerides(pd.DataFrame([EPH_G03]))
    sat = physics.satellite_state(eph, 3, T0, AUSTIN)
    rng = np.linalg.norm(sat.p - AUSTIN)
    assert 19.5e6 < rng < 26.0e6
    assert sat.el > 0                                     # PRN 3 was tracked, so above horizon
    assert 0.0 < sat.tropo < 30.0 and sat.iono == 0.0     # no Klobuchar coefficients given


def test_tropo_zenith_delay_is_standard():
    zd = gps.tropo_saastamoinen(np.deg2rad(30.0), 0.0, np.pi / 2)
    assert 2.3 < zd < 2.6                                 # ~2.4 m at sea level
    assert gps.tropo_saastamoinen(np.deg2rad(30.0), 0.0, np.deg2rad(10)) > 5 * zd * 0.9


def test_klobuchar_night_floor():
    alpha, beta = [1e-8, 0, 0, 0], [1e5, 0, 0, 0]
    # Zenith at longitude 0, GPS week start (local midnight): only the 5 ns floor.
    d = gps.iono_klobuchar(0.0, 0.0, 0.0, 0.0, np.pi / 2, alpha, beta)
    assert d == pytest.approx(C * 5e-9 * (1 + 16 * (0.53 - 0.5) ** 3), rel=1e-6)


def _synthetic_epoch(eph, p_true, b_true, v_true, d_true):
    rows = []
    for prn in eph.prns:
        sat = physics.satellite_state(eph, prn, T0, p_true, b_true)
        rows.append((prn, physics.m_rho(p_true, b_true, sat),
                     physics.m_rhodot(p_true, v_true, d_true, sat)))
    return pd.DataFrame(rows, columns=["prn", "rho", "rhodot"])


@pytest.mark.skipif(not HAVE_RUN, reason="cleanStatic test run not available")
def test_spp_recovers_truth_from_noise_free_model_observables():
    eph_df, _ = read_nav(glob.glob(str(RUN / "*.*N"))[0])
    eph = Ephemerides(eph_df)
    v_true, b_true, d_true = np.array([3.0, -1.0, 0.2]), 1234.5, 0.7
    obs = _synthetic_epoch(eph, AUSTIN, b_true, v_true, d_true)
    s = solve_epoch(eph, T0, obs, el_mask_deg=0.0)
    assert np.linalg.norm(s["p"] - AUSTIN) < 1e-3
    assert abs(s["b"] - b_true) < 1e-3
    assert np.linalg.norm(s["v"] - v_true) < 1e-4 and abs(s["d"] - d_true) < 1e-4


@pytest.mark.skipif(not HAVE_RUN, reason="cleanStatic test run not available")
def test_real_data_spp_and_dump_reader():
    from corenav.io.gnsssdr import read_observables
    eph_df, iono = read_nav(glob.glob(str(RUN / "*.*N"))[0])
    eph = Ephemerides(eph_df)
    week = int(eph_df.week.iloc[0])
    dump = read_observables(RUN, week)
    rinex = read_obs(glob.glob(str(RUN / "*.*O"))[0])
    assert dump.t.nunique() > rinex.t.nunique()            # dump has no gaps
    assert dump.cn0.notna().all()
    m = dump.merge(rinex, on="prn", suffixes=("_d", "_r"))
    m = m[np.abs(m.t_d - m.t_r) < 1e-3]
    assert np.max(np.abs(m.rho_d - m.rho_r)) < 1e-2
    assert np.max(np.abs(m.rhodot_d - m.rhodot_r)) < 1e-2
    # Static antenna: SPP velocity ~0 and positions within a few meters of each other.
    sols = [solve_epoch(eph, t, g, iono) for t, g in list(dump.groupby("t"))[::10]]
    sols = [s for s in sols if s is not None]               # < 4 satellites at startup
    assert len(sols) > 15
    P = np.array([s["p"] for s in sols])
    V = np.array([s["v"] for s in sols])
    assert np.all(np.linalg.norm(P - P.mean(0), axis=1) < 20.0)
    assert np.linalg.norm(V.mean(0)) < 0.2
