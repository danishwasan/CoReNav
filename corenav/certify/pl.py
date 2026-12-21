"""Certification: innovation test, minimal detectable noncentrality, worst-case
undetected bias and protection level (paper Sec. IV-E, Eqs. lambdadet, bmax, pl).

All functions are pure numerics on the quantities the trusted filter's update
exposes (corenav.nav.ekf.UpdateInfo): the innovation nu_k, its covariance C_k
and the Kalman gain K_k, from which S_k = [I_3 0] K_k.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2, ncx2


def kappa_ir(p_ir, dim=3):
    """kappa_IR = sqrt(F^-1_{chi^2_dim}(1 - P_IR))."""
    return float(np.sqrt(chi2.ppf(1.0 - p_ir, dim)))


@lru_cache(maxsize=4096)
def _zeta_det_cached(dof, tau_T, p_ir):
    # Missed-detection probability of the test T > tau_T under noncentrality z:
    # F_{chi^2_dof(z)}(tau_T), decreasing in z. zeta_det is where it equals P_IR.
    f = lambda z: ncx2.cdf(tau_T, dof, z) - p_ir if z > 0 else chi2.cdf(tau_T, dof) - p_ir
    if f(0.0) <= 0.0:
        return 0.0                       # the test alarms with prob. >= 1 - P_IR even without a shift
    hi = max(1.0, tau_T)
    while f(hi) > 0.0:
        hi *= 2.0
        if hi > 1e9:
            return np.inf
    return float(brentq(f, 0.0, hi, xtol=1e-10, rtol=1e-12))


def zeta_det(dof, tau_T, p_ir):
    """Minimal detectable noncentrality (Eq. lambdadet):
    min { zeta >= 0 : F_{chi^2_dof(zeta)}(tau_T) <= P_IR }."""
    if dof <= 0:
        return 0.0
    return _zeta_det_cached(int(dof), float(tau_T), float(p_ir))


def tau_T_from_pfa(dof, p_fa):
    """Innovation-test threshold for a false-alarm probability p_fa under chi^2_dof.
    (The paper calibrates tau_T on attack-free data; this is the nominal value.)"""
    return float(chi2.ppf(1.0 - p_fa, dof))


def b_max(S_pos, C, zeta):
    """Worst-case position bias of a shift with Delta^T C^-1 Delta <= zeta
    (Eq. bmax): sqrt(zeta) * sigma_max(S_k C_k^{1/2})."""
    if zeta == 0.0 or S_pos.size == 0:
        return 0.0
    if not np.isfinite(zeta):
        return np.inf
    L = np.linalg.cholesky(C)            # C = L L^T; sigma_max(S C^{1/2}) = sigma_max(S L)
    return float(np.sqrt(zeta) * np.linalg.norm(S_pos @ L, 2))


def worst_case_shift(S_pos, C, zeta):
    """The shift Delta attaining b_max: Delta = sqrt(zeta) L v1, v1 the top right
    singular vector of S L. Used by the defense-aware attack (profile 6) and the
    unit test of Prop. 3."""
    L = np.linalg.cholesky(C)
    _, s, Vt = np.linalg.svd(S_pos @ L)
    return np.sqrt(zeta) * (L @ Vt[0])


@dataclass
class Certificate:
    pl: float              # protection level (m), 3-D
    hpl: float             # horizontal protection level (m), from the 2x2 block and chi^2_2
    sigma_term: float      # kappa_IR sqrt(lambda_max(Sigma_p))
    b_max: float
    zeta_det: float
    T: float               # innovation test statistic
    dof: int
    tau_T: float
    alert: bool            # T > tau_T or a trusted CUSUM above tau
    available: bool        # no alert and PL <= AL
    p_ir_eff: float        # P_IR / N_c


def certify(Sigma_p, info=None, *, p_ir, tau_T=None, p_fa=1e-3, n_c=1, al=np.inf,
            cusum_alert=False, C_ne=None):
    """Protection level of a position estimate with error covariance Sigma_p
    (3x3, ECEF), given the trusted update `info` (UpdateInfo or None when no
    GNSS observable is trusted, e.g. full capture: then b_max = 0 and the PL is
    the inertial one).

    tau_T: innovation-test threshold; if None it is the chi^2_dof quantile
    1 - p_fa (replace by the value calibrated on attack-free data).
    n_c: number of candidate trusted sets the test could choose among; P_IR is
    replaced by P_IR / n_c in kappa_IR and zeta_det.
    C_ne: optional 3x3 rotation ECEF -> local NED (rows N, E, D) for the HPL.
    """
    p = p_ir / max(int(n_c), 1)
    k3 = kappa_ir(p, 3)
    lam = float(np.max(np.linalg.eigvalsh(0.5 * (Sigma_p + Sigma_p.T))))
    sig = k3 * np.sqrt(max(lam, 0.0))
    if info is None or info.dof == 0:
        T, dof, tT, z, bm = 0.0, 0, np.nan, 0.0, 0.0
        bm_h = 0.0
    else:
        dof = info.dof
        tT = tau_T if tau_T is not None else tau_T_from_pfa(dof, p_fa)
        T = float(info.T)
        z = zeta_det(dof, tT, p)
        bm = b_max(info.S_pos, info.S, z)
        bm_h = bm if C_ne is None else b_max(C_ne[:2] @ info.S_pos, info.S, z)
    pl = sig + bm
    if C_ne is not None:
        Sh = C_ne[:2] @ Sigma_p @ C_ne[:2].T
        lam_h = float(np.max(np.linalg.eigvalsh(0.5 * (Sh + Sh.T))))
        hpl = kappa_ir(p, 2) * np.sqrt(max(lam_h, 0.0)) + bm_h
    else:
        hpl = pl
    alert = bool(cusum_alert or (dof > 0 and T > tT))
    return Certificate(pl=pl, hpl=hpl, sigma_term=sig, b_max=bm, zeta_det=z, T=T, dof=dof,
                       tau_T=tT, alert=alert, available=(not alert) and hpl <= al, p_ir_eff=p)
