"""Closed-form observation models m^iota(x, xi^s) of the SCM (paper Eqs. pr-cp).

  m^rho(x)    = ||p - p^s|| + b - c dt^s + T^s + I^s
  m^rhodot(x) = (v - v^s)^T 1^s + d - c ddt^s
  m^Phi(x)    = ||p - p^s|| + b - c dt^s + T^s - I^s     (lambda N^s added by the caller)
  m^eta       = 0

with b, d the receiver clock bias and drift in meters and m/s, 1^s the unit
vector from the satellite to the platform, T^s and I^s the broadcast-model
tropospheric and ionospheric delays. Whatever these models omit (residual
atmosphere, multipath, noise) is the job of the learned residuals g_theta.

The satellite state xi^s is a function of the platform state and the
ephemeris only: the transmit time follows from a light-time iteration on the
geometric range, never from the measured (possibly spoofed) pseudorange.
"""
from dataclasses import dataclass

import numpy as np

from ..io.rinex import C
from ..nav.earth import ecef_to_geodetic, C_n_e
from . import gps


@dataclass
class SatState:
    """Satellite state xi^s and geometry for one satellite at one epoch."""
    prn: int
    p: np.ndarray        # ECEF position at transmit time, in the ECEF frame at reception (m)
    v: np.ndarray        # ECEF velocity (m/s), same frame
    dt: float            # clock offset incl. relativity and T_GD (s)
    ddt: float           # clock drift (s/s)
    el: float            # elevation (rad)
    az: float            # azimuth (rad)
    tropo: float         # slant tropospheric delay (m)
    iono: float          # slant L1 ionospheric delay (m)


def _rot_sagnac(vec, tau):
    """Rotate an ECEF vector from the frame at transmit time to the frame at reception."""
    a = gps.OMEGA_E_GPS * tau
    c, s = np.cos(a), np.sin(a)
    return np.array([c * vec[0] + s * vec[1], -s * vec[0] + c * vec[1], vec[2]])


def elev_azim(p_rx, p_sat):
    lat, lon, _ = ecef_to_geodetic(p_rx)
    los_n = C_n_e(lat, lon).T @ (p_sat - p_rx)
    horiz = np.hypot(los_n[0], los_n[1])
    return np.arctan2(-los_n[2], horiz), np.arctan2(los_n[1], los_n[0]) % (2 * np.pi)


def satellite_state(eph, prn, t_rx, p_rx, b_rx=0.0, iono_coefs=None):
    """xi^s for PRN at receiver time t_rx (GPS s), given the platform position
    p_rx (ECEF, m) and receiver clock bias b_rx (m). Returns None if no
    ephemeris is available.
    """
    e = eph.select(prn, t_rx)
    if e is None:
        return None
    t_true = t_rx - b_rx / C                 # receiver time corrected to GPS time
    tau = 0.075                              # initial light time (s)
    for _ in range(3):
        t_tx = t_true - tau
        p_s = gps.sat_position(e, t_tx)
        tau = np.linalg.norm(_rot_sagnac(p_s, tau) - p_rx) / C
    t_tx = t_true - tau
    p_s, v_s, dt_s, ddt_s = gps.sat_state(e, t_tx)
    p_s, v_s = _rot_sagnac(p_s, tau), _rot_sagnac(v_s, tau)
    if np.linalg.norm(p_rx) < 6.0e6:
        # No meaningful platform position yet (e.g. a solver started at the
        # Earth's centre): geometry-dependent terms are undefined, so skip them.
        return SatState(prn=int(prn), p=p_s, v=v_s, dt=float(dt_s), ddt=float(ddt_s),
                        el=np.pi / 2, az=0.0, tropo=0.0, iono=0.0)
    el, az = elev_azim(p_rx, p_s)
    lat, lon, h = ecef_to_geodetic(p_rx)
    coefs = iono_coefs or {}
    return SatState(prn=int(prn), p=p_s, v=v_s, dt=float(dt_s), ddt=float(ddt_s),
                    el=float(el), az=float(az),
                    tropo=float(gps.tropo_saastamoinen(lat, h, el)),
                    iono=float(gps.iono_klobuchar(t_tx, lat, lon, az, el,
                                                  coefs.get("alpha"), coefs.get("beta"))))


def unit_sat_to_platform(p, sat):
    d = p - sat.p
    return d / np.linalg.norm(d)


def m_rho(p, b, sat):
    return np.linalg.norm(p - sat.p) + b - C * sat.dt + sat.tropo + sat.iono


def m_rhodot(p, v, d, sat):
    return (v - sat.v) @ unit_sat_to_platform(p, sat) + d - C * sat.ddt


def m_phi(p, b, sat):
    """Carrier phase model without the ambiguity term lambda N^s."""
    return np.linalg.norm(p - sat.p) + b - C * sat.dt + sat.tropo - sat.iono


def jac_rho(p, sat):
    """d m^rho / d(p, b): the row [1^s, 1]."""
    return np.append(unit_sat_to_platform(p, sat), 1.0)
