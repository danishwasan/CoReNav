"""GPS satellite state from the broadcast ephemeris, and atmospheric models.

Orbit and clock: IS-GPS-200 user algorithm (Table 20-IV), with the
relativistic clock correction and the L1 C/A group delay T_GD.
Troposphere: Saastamoinen zenith delay with a standard atmosphere and the
1/cos(z) mapping, as implemented in RTKLIB (`tropmodel`), which GNSS-SDR's
own PVT uses.
Ionosphere: broadcast Klobuchar model (IS-GPS-200, Fig. 20-4).
"""
import numpy as np

from ..io.rinex import C, SEC_PER_WEEK

MU_GPS = 3.986005e14            # IS-GPS-200 value (differs from WGS-84 MU)
OMEGA_E_GPS = 7.2921151467e-5
F_REL = -4.442807633e-10        # s / sqrt(m)
MAX_EPH_AGE = 4 * 3600.0        # select ephemerides within +/- 4 h of toe


# ------------------------------------------------------------- ephemerides
class Ephemerides:
    """Broadcast ephemerides indexed by PRN; selects the closest healthy one."""

    def __init__(self, eph_df):
        df = eph_df[eph_df["health"] == 0].copy()
        df["toe_abs"] = df["week"] * SEC_PER_WEEK + df["toe"]
        # Plain dicts of floats: pandas scalar access is ~100x slower in the
        # orbit computation, which runs for every satellite and epoch.
        self._by_prn = {}
        for p, g in df.groupby("prn"):
            g = g.sort_values("toe_abs")
            recs = [{k: float(v) for k, v in r.items()} for r in g.to_dict("records")]
            self._by_prn[int(p)] = (g["toe_abs"].to_numpy(), recs)

    @property
    def prns(self):
        return sorted(self._by_prn)

    def select(self, prn, t):
        """Ephemeris (dict) for PRN at GPS time t, or None."""
        entry = self._by_prn.get(int(prn))
        if entry is None:
            return None
        toe_abs, recs = entry
        dt = np.abs(toe_abs - t)
        k = int(np.argmin(dt))
        return recs[k] if dt[k] <= MAX_EPH_AGE else None


def _wrap_week(dt):
    """Account for beginning/end-of-week crossover (IS-GPS-200 20.3.3.4.3)."""
    return dt - SEC_PER_WEEK * np.round(dt / SEC_PER_WEEK)


def sat_clock(eph, t):
    """Satellite clock offset dt_sv (s) at GPS time t, for L1 C/A users.

    Includes the relativistic correction and subtracts T_GD.
    """
    tk = _wrap_week(t - eph["toc"])
    E = _eccentric_anomaly(eph, t)
    dtr = F_REL * eph["e"] * eph["sqrt_a"] * np.sin(E)
    return eph["af0"] + eph["af1"] * tk + eph["af2"] * tk**2 + dtr - eph["tgd"]


def sat_clock_drift(eph, t):
    """Satellite clock drift (s/s); the relativistic rate term is neglected (<1e-12)."""
    tk = _wrap_week(t - eph["toc"])
    return eph["af1"] + 2.0 * eph["af2"] * tk


def _eccentric_anomaly(eph, t):
    a = eph["sqrt_a"] ** 2
    n = np.sqrt(MU_GPS / a**3) + eph["delta_n"]
    tk = _wrap_week(t - (eph["week"] * SEC_PER_WEEK + eph["toe"]))
    M = eph["m0"] + n * tk
    E = M
    for _ in range(12):
        E = M + eph["e"] * np.sin(E)
    return E


def sat_position(eph, t):
    """Satellite ECEF position (m) at GPS (transmit) time t, in the ECEF frame at t."""
    a = eph["sqrt_a"] ** 2
    tk = _wrap_week(t - (eph["week"] * SEC_PER_WEEK + eph["toe"]))
    E = _eccentric_anomaly(eph, t)
    e = eph["e"]
    nu = np.arctan2(np.sqrt(1.0 - e**2) * np.sin(E), np.cos(E) - e)
    phi = nu + eph["omega"]
    s2, c2 = np.sin(2 * phi), np.cos(2 * phi)
    u = phi + eph["cus"] * s2 + eph["cuc"] * c2
    r = a * (1.0 - e * np.cos(E)) + eph["crs"] * s2 + eph["crc"] * c2
    i = eph["i0"] + eph["idot"] * tk + eph["cis"] * s2 + eph["cic"] * c2
    x_orb, y_orb = r * np.cos(u), r * np.sin(u)
    Om = (eph["omega0"] + (eph["omega_dot"] - OMEGA_E_GPS) * tk
          - OMEGA_E_GPS * eph["toe"])
    return np.array([x_orb * np.cos(Om) - y_orb * np.cos(i) * np.sin(Om),
                     x_orb * np.sin(Om) + y_orb * np.cos(i) * np.cos(Om),
                     y_orb * np.sin(i)])


def sat_state(eph, t, h=0.5):
    """Position (m), velocity (m/s), clock offset (s) and drift (s/s) at time t.

    The velocity is a central difference over +/- h seconds; its error is
    below 1 mm/s for GPS orbits with h = 0.5 s.
    """
    p = sat_position(eph, t)
    v = (sat_position(eph, t + h) - sat_position(eph, t - h)) / (2.0 * h)
    return p, v, sat_clock(eph, t), sat_clock_drift(eph, t)


# -------------------------------------------------------------- atmosphere
def tropo_saastamoinen(lat, h, el, humidity=0.7):
    """Slant tropospheric delay (m); RTKLIB tropmodel (standard atmosphere)."""
    if h < -100.0 or h > 1e4 or el <= 0:
        return 0.0
    hgt = max(h, 0.0)
    pres = 1013.25 * (1.0 - 2.2557e-5 * hgt) ** 5.2568
    temp = 15.0 - 6.5e-3 * hgt + 273.16
    e = 6.108 * humidity * np.exp((17.15 * temp - 4684.0) / (temp - 38.45))
    z = np.pi / 2.0 - el
    trph = 0.0022768 * pres / (1.0 - 0.00266 * np.cos(2.0 * lat) - 0.00028 * hgt / 1e3) / np.cos(z)
    trpw = 0.002277 * (1255.0 / temp + 0.05) * e / np.cos(z)
    return trph + trpw


def iono_klobuchar(t, lat, lon, az, el, alpha, beta):
    """L1 slant ionospheric delay (m) from the broadcast Klobuchar model.

    lat, lon, az, el in radians. Returns 0 when the coefficients are unknown.
    """
    if alpha is None or beta is None:
        return 0.0
    tow = t % SEC_PER_WEEK
    phi_u, lam_u = lat / np.pi, lon / np.pi          # semicircles
    E = el / np.pi
    psi = 0.0137 / (E + 0.11) - 0.022
    phi_i = np.clip(phi_u + psi * np.cos(az), -0.416, 0.416)
    lam_i = lam_u + psi * np.sin(az) / np.cos(phi_i * np.pi)
    phi_m = phi_i + 0.064 * np.cos((lam_i - 1.617) * np.pi)
    t_loc = (4.32e4 * lam_i + tow) % 86400.0
    F = 1.0 + 16.0 * (0.53 - E) ** 3
    amp = max(sum(a * phi_m**n for n, a in enumerate(alpha)), 0.0)
    per = max(sum(b * phi_m**n for n, b in enumerate(beta)), 72000.0)
    x = 2.0 * np.pi * (t_loc - 50400.0) / per
    if abs(x) < 1.57:
        delay = F * (5e-9 + amp * (1.0 - x**2 / 2.0 + x**4 / 24.0))
    else:
        delay = F * 5e-9
    return C * delay
