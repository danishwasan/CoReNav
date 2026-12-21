"""WGS-84 Earth model, frame conversions, and rotation utilities.

Conventions (Groves, Principles of GNSS, Inertial, and Multisensor Integrated
Navigation Systems, 2nd ed., 2013):
  e  ECEF frame, i  ECI frame, n  local NED frame, b  body frame (x forward,
  y right, z down).
  C_b_e is the rotation matrix that maps body-frame vectors into ECEF.
"""
import numpy as np

# WGS-84
R0 = 6378137.0                 # equatorial radius (m)
F = 1.0 / 298.257223563        # flattening
E2 = F * (2.0 - F)             # first eccentricity squared
RP = R0 * (1.0 - F)            # polar radius (m)
OMEGA_IE = 7.292115e-5         # Earth rotation rate (rad/s)
MU = 3.986004418e14            # gravitational constant (m^3/s^2)
OMEGA_IE_VEC = np.array([0.0, 0.0, OMEGA_IE])


# ---------------------------------------------------------------- rotations
def skew(v):
    """Skew-symmetric matrix [v x] for a 3-vector, or a stack (..., 3)."""
    v = np.asarray(v, dtype=float)
    z = np.zeros(v.shape[:-1])
    return np.stack([
        np.stack([z, -v[..., 2], v[..., 1]], -1),
        np.stack([v[..., 2], z, -v[..., 0]], -1),
        np.stack([-v[..., 1], v[..., 0], z], -1),
    ], -2)


def so3_exp(phi):
    """Rotation matrix exp([phi x]) (Rodrigues); phi is (3,) or (..., 3)."""
    phi = np.asarray(phi, dtype=float)
    th = np.linalg.norm(phi, axis=-1)[..., None, None]
    K = skew(phi)
    small = th < 1e-8
    th_s = np.where(small, 1.0, th)
    a = np.where(small, 1.0 - th**2 / 6.0, np.sin(th_s) / th_s)
    b = np.where(small, 0.5 - th**2 / 24.0, (1.0 - np.cos(th_s)) / th_s**2)
    eye = np.broadcast_to(np.eye(3), K.shape)
    return eye + a * K + b * (K @ K)


def so3_log(C):
    """Rotation vector phi with exp([phi x]) = C; C is (3, 3) or (..., 3, 3)."""
    C = np.asarray(C, dtype=float)
    tr = np.trace(C, axis1=-2, axis2=-1)
    cos_th = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(cos_th)
    w = np.stack([C[..., 2, 1] - C[..., 1, 2],
                  C[..., 0, 2] - C[..., 2, 0],
                  C[..., 1, 0] - C[..., 0, 1]], -1)
    small = th < 1e-6
    th_s = np.where(small, 1.0, th)
    scale = np.where(small, 0.5 + th**2 / 12.0, th_s / (2.0 * np.sin(th_s)))
    if np.any(np.pi - th < 1e-4):
        raise ValueError("so3_log: rotation angle too close to pi")
    return scale[..., None] * w


def rot_z(angle):
    """Rotation matrix about z by `angle` (passive frame rotation, Groves 2.25)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def euler_to_C_b_n(roll, pitch, yaw):
    """Body-to-NED rotation matrix from Euler angles (Groves 2.22); vectorized."""
    roll, pitch, yaw = (np.asarray(a, dtype=float) for a in (roll, pitch, yaw))
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    C = np.empty(roll.shape + (3, 3))
    C[..., 0, 0] = cp * cy
    C[..., 0, 1] = -cr * sy + sr * sp * cy
    C[..., 0, 2] = sr * sy + cr * sp * cy
    C[..., 1, 0] = cp * sy
    C[..., 1, 1] = cr * cy + sr * sp * sy
    C[..., 1, 2] = -sr * cy + cr * sp * sy
    C[..., 2, 0] = -sp
    C[..., 2, 1] = sr * cp
    C[..., 2, 2] = cr * cp
    return C


# ----------------------------------------------------------- frame changes
def geodetic_to_ecef(lat, lon, h):
    lat, lon, h = (np.asarray(a, dtype=float) for a in (lat, lon, h))
    RE = R0 / np.sqrt(1.0 - E2 * np.sin(lat) ** 2)
    return np.stack([(RE + h) * np.cos(lat) * np.cos(lon),
                     (RE + h) * np.cos(lat) * np.sin(lon),
                     ((1.0 - E2) * RE + h) * np.sin(lat)], -1)


def ecef_to_geodetic(r):
    """ECEF (..., 3) -> (lat, lon, h); Bowring's method, iterated to < 1e-12 rad."""
    r = np.asarray(r, dtype=float)
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - E2))
    for _ in range(6):
        RE = R0 / np.sqrt(1.0 - E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - RE
        lat = np.arctan2(z, p * (1.0 - E2 * RE / (RE + h)))
    RE = R0 / np.sqrt(1.0 - E2 * np.sin(lat) ** 2)
    h = p / np.cos(lat) - RE
    return lat, lon, h


def C_n_e(lat, lon):
    """NED-to-ECEF rotation matrix (Groves 2.150, transposed); vectorized."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    sl, cl = np.sin(lat), np.cos(lat)
    so, co = np.sin(lon), np.cos(lon)
    C = np.empty(lat.shape + (3, 3))
    C[..., 0, 0] = -sl * co
    C[..., 0, 1] = -so
    C[..., 0, 2] = -cl * co
    C[..., 1, 0] = -sl * so
    C[..., 1, 1] = co
    C[..., 1, 2] = -cl * so
    C[..., 2, 0] = cl
    C[..., 2, 1] = 0.0
    C[..., 2, 2] = -sl
    return C


# ------------------------------------------------------------------ gravity
def gravity_ned(lat, h):
    """Acceleration due to gravity (gravitation + centrifugal) in NED (m/s^2).

    Somigliana model on the ellipsoid with the height correction of
    Groves (2.139); valid for heights well below 10 km.
    """
    lat, h = np.asarray(lat, dtype=float), np.asarray(h, dtype=float)
    s2 = np.sin(lat) ** 2
    g0 = 9.7803253359 * (1.0 + 0.001931853 * s2) / np.sqrt(1.0 - E2 * s2)
    m = OMEGA_IE**2 * R0**2 * RP / MU
    gd = g0 * (1.0 - 2.0 / R0 * (1.0 + F * (1.0 - 2.0 * s2) + m) * h
               + 3.0 * h**2 / R0**2)
    gn = -8.08e-9 * h * np.sin(2.0 * lat)
    return np.stack([gn, np.zeros_like(gn), gd], -1)


def gravity_ecef(r):
    """Acceleration due to gravity in ECEF at ECEF position(s) r (..., 3)."""
    lat, lon, h = ecef_to_geodetic(r)
    g_n = gravity_ned(lat, h)
    return np.einsum("...ij,...j->...i", C_n_e(lat, lon), g_n)
