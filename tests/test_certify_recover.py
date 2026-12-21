"""Certification (zeta_det, b_max, Prop. 3) and counterfactual recovery (Lemma 1)."""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2, ncx2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from corenav.certify.pl import (b_max, certify, kappa_ir, worst_case_shift,  # noqa: E402
                                zeta_det)


# ------------------------------------------------------------------ zeta_det
@pytest.mark.parametrize("dof,tau,p", [(1, 10.83, 1e-3), (12, 32.9, 1e-4), (30, 59.7, 1e-2),
                                       (5, 20.5, 1e-7)])
def test_zeta_det_matches_scipy_ncx2(dof, tau, p):
    z = zeta_det(dof, tau, p)
    assert z > 0
    assert ncx2.cdf(tau, dof, z) == pytest.approx(p, rel=1e-6)
    assert ncx2.cdf(tau, dof, 0.99 * z) > p            # minimal: a smaller zeta is not detected reliably


def test_zeta_det_is_zero_when_the_test_always_alarms():
    assert zeta_det(3, 0.01, 1e-3) == 0.0


# ------------------------------------------------------------------ b_max
def test_b_max_equals_brute_force_maximum():
    rng = np.random.default_rng(1)
    n = 8
    A = rng.standard_normal((n, n))
    C = A @ A.T + n * np.eye(n)
    S = rng.standard_normal((3, n))
    z = 7.3
    bm = b_max(S, C, z)
    L = np.linalg.cholesky(C)
    u = rng.standard_normal((200_000, n))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    D = np.sqrt(z) * u @ L.T                              # Delta^T C^-1 Delta = z exactly
    assert np.max(np.linalg.norm(D @ S.T, axis=1)) <= bm * (1 + 1e-9)
    d = worst_case_shift(S, C, z)
    assert d @ np.linalg.solve(C, d) == pytest.approx(z, rel=1e-9)
    assert np.linalg.norm(S @ d) == pytest.approx(bm, rel=1e-9)


# ------------------------------------------------------------------ Prop. 3
def _toy(rng, n_meas=10, n_state=7):
    """Linear-Gaussian update: prior N(0, P), y = H x + v + Delta, v ~ N(0, R)."""
    A = rng.standard_normal((n_state, n_state))
    P = A @ A.T / n_state + 0.5 * np.eye(n_state)
    H = rng.standard_normal((n_meas, n_state))
    R = np.diag(rng.uniform(0.5, 2.0, n_meas))
    C = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(C)
    Ppost = (np.eye(n_state) - K @ H) @ P
    return P, H, R, C, K, Ppost


@pytest.mark.parametrize("scale", [0.0, 0.5, 1.0, 1.3, 3.0])
def test_prop3_miss_rate_below_p_ir_under_worst_case_shift(scale):
    """Pr(||e_pos|| > PL and no alert) <= P_IR for the worst-case shift
    direction at several sizes around zeta_det (the bound is tight near 1)."""
    rng = np.random.default_rng(7)
    P, H, R, C, K, Ppost = _toy(rng)
    p_ir, tau = 1e-2, chi2.ppf(1 - 1e-3, H.shape[0])
    S = K[:3]
    z = zeta_det(H.shape[0], tau, p_ir)
    pl = kappa_ir(p_ir) * np.sqrt(np.max(np.linalg.eigvalsh(Ppost[:3, :3]))) + b_max(S, C, z)
    D = scale * worst_case_shift(S, C, z)
    n = 400_000
    x = rng.multivariate_normal(np.zeros(len(P)), P, n)
    v = rng.multivariate_normal(np.zeros(len(R)), R, n)
    y = x @ H.T + v + D
    nu = y                                                 # prior mean 0
    T = np.einsum("ij,ij->i", nu, np.linalg.solve(C, nu.T).T)
    xhat = nu @ K.T
    err = np.linalg.norm(xhat[:, :3] - x[:, :3], axis=1)
    p_hmi = np.mean((err > pl) & (T <= tau))
    assert p_hmi <= p_ir + 3 * np.sqrt(p_ir / n)


def test_certify_full_capture_gives_inertial_pl():
    Sig = np.diag([4.0, 1.0, 9.0])
    c = certify(Sig, None, p_ir=1e-3)
    assert c.b_max == 0.0 and not c.alert
    assert c.pl == pytest.approx(kappa_ir(1e-3) * 3.0)


# ------------------------------------------------------------------ Lemma 1
import check_ekf_consistency as cc                            # noqa: E402

needs_run = pytest.mark.skipif(not glob.glob(str(cc.RUN / "*.*N")), reason="needs cleanStatic nav file")


@needs_run
def test_lemma1_counterfactual_mean_equals_trusted_posterior():
    """On the real filter: exclude one satellite, regenerate its observables
    from the white model at particles of the trusted posterior and pass them
    through Pi from the trusted prediction. The particle mean of the output
    equals the trusted posterior mean (up to Monte Carlo error), and Sigma^cf
    equals the trusted posterior covariance."""
    from corenav.io.rinex import read_nav
    from corenav.models.gps import Ephemerides
    from corenav.nav import earth
    from corenav.nav.ekf import R, NavFilter, SensorStream, load_config
    from corenav.recover.cf import WhiteGenerator, recover
    from corenav.sim import gnss as gsim
    from corenav.sim import imu

    eph = Ephemerides(read_nav(glob.glob(str(cc.RUN / "*.*N"))[0])[0])
    cfg = load_config()
    cfg["measurement"]["rho_gm"] = False
    grade = imu.load_grade("scha63t", overrides={"bias_corr_time_s": 300.0, "odo_noise_std_mps": 0.05})
    rng = np.random.default_rng(3)
    r0 = earth.geodetic_to_ecef(np.deg2rad(30.2875), np.deg2rad(-97.7357), 166.0)
    traj = imu.static_trajectory(r0, 12.0, t0=cc.T0)
    sens = imu.simulate(traj, grade, seed=3)
    pr = cfg["process"]
    cb, cd = gsim.simulate_clock(traj.t, rng, pr["clock_bias_psd"], pr["clock_drift_psd"], b0=100.0)
    obs = gsim.simulate_observables(traj, np.arange(0, len(traj.t), 10), cb, cd, eph, cfg, rng)
    F = NavFilter(grade, cfg)
    F.initialize(traj.t[0], traj.C_b_e[0], np.zeros(3), r0, cb[0], cd[0])
    st = SensorStream(sens)
    epochs = list(obs.groupby("t", sort=True))
    for t, rows in epochs[1:-1]:
        st.advance(F, t)
        F.gnss_update(t, rows, F.satellite_states(t, rows.prn.to_numpy(), eph), use=("rho", "rhodot"))
    t, rows = epochs[-1]
    st.advance(F, t)
    sats = F.satellite_states(t, rows.prn.to_numpy(), eph)
    excl = int(rows.prn.iloc[0])
    pred = F.copy()
    post = F.copy()
    rows_T, rows_S = rows[rows.prn != excl], rows[rows.prn == excl]
    post.gnss_update(t, rows_T, sats, use=("rho", "rhodot"))
    m = cfg["measurement"]
    n_p = 20_000
    gen = WhiteGenerator({"rho": m["rho_sigma_a_m"], "rhodot": m["rhodot_sigma_a_mps"]}, n_p,
                         np.random.default_rng(5))
    out = recover(t, pred, post, rows_T, rows_S, sats, gen, n_p, np.random.default_rng(6),
                  use=("rho", "rhodot"))
    sd = np.sqrt(np.diag(post.P[R, R]))
    assert np.all(np.abs(out["r_cf"] - post.r) < 5 * sd / np.sqrt(n_p) + 1e-6)
    # Sigma^cf = P+ up to sampling error, judged relative to sd_i sd_j (an
    # off-diagonal term near zero has no meaningful relative error).
    dn = (out["cov_pos"] - post.P[R, R]) / np.outer(sd, sd)
    assert np.max(np.abs(dn)) < 0.05


@needs_run
def test_antithetic_recovery_has_no_monte_carlo_error_in_the_mean():
    """Full capture with a large posterior covariance: with antithetic pairs the
    counterfactual mean equals the trusted posterior to rounding with only 100
    particles; with plain draws it scatters by ~sqrt(P+/N_p)."""
    from corenav.io.rinex import read_nav
    from corenav.models.gps import Ephemerides
    from corenav.nav import earth
    from corenav.nav.ekf import CB, R, NavFilter, load_config
    from corenav.recover.cf import WhiteGenerator, recover
    from corenav.sim import imu
    eph = Ephemerides(read_nav(glob.glob(str(cc.RUN / "*.*N"))[0])[0])
    cfg = load_config()
    cfg["measurement"]["rho_gm"] = False
    grade = imu.load_grade("scha63t", overrides={"bias_corr_time_s": 300.0, "odo_noise_std_mps": 0.05})
    r0 = earth.geodetic_to_ecef(np.deg2rad(30.2875), np.deg2rad(-97.7357), 166.0)
    F = NavFilter(grade, cfg)
    F.initialize(cc.T0, np.eye(3), np.zeros(3), r0, 100.0, 0.0)
    F.P[R, R] = np.eye(3) * 30.0**2                 # long inertial coast
    F.P[CB, CB] = 300.0**2
    sats = {p: s for p in eph.prns
            if (s := __import__("corenav.models.physics", fromlist=["x"]).satellite_state(eph, p, cc.T0, r0, 100.0))
            and s.el > 0.3}
    import pandas as pd
    rows_S = pd.DataFrame({"prn": list(sats), "rho": np.nan, "rhodot": np.nan, "phi": np.nan, "lli": 0})
    rows_T = rows_S.iloc[:0]
    m = cfg["measurement"]
    errs = {}
    for anti in (True, False):
        e = []
        for k in range(8):
            gen = WhiteGenerator({"rho": m["rho_sigma_a_m"], "rhodot": m["rhodot_sigma_a_mps"]}, 100,
                                 np.random.default_rng(k), antithetic=anti)
            out = recover(cc.T0, F.copy(), F.copy(), rows_T, rows_S, sats, gen, 100,
                          np.random.default_rng(100 + k), use=("rho", "rhodot"), antithetic=anti)
            e.append(np.linalg.norm(out["r_cf"] - F.r))
        errs[anti] = max(e)
    assert errs[True] < 0.05                         # metres, with sigma = 30 m per axis
    assert errs[False] > 1.0
