"""Discrete ECEF strapdown mechanization.

The IMU simulator (corenav.sim.imu) is defined as the exact inverse of
`mechanize_step`. Driving this mechanization with error-free simulated IMU
data therefore reproduces the reference trajectory to round-off.

One step from epoch k to k+1, with dt = t[k+1] - t[k] and the IMU sample
(f_k, w_k) held constant over the interval:
  attitude  C[k+1] = Rz(w_ie dt) C[k] exp([w_k dt x]),  Rz passive (earth.rot_z)
            (exact for a constant body rate in the inertial frame)
  velocity  v[k+1] = v[k] + (C_mid f_k + g(r[k]) - 2 W_ie v[k]) dt,
            with C_mid = Rz(w_ie dt/2) C[k] exp([w_k dt/2 x]), the ECEF
            attitude at mid-interval
  position  r[k+1] = r[k] + (v[k] + v[k+1]) dt / 2
"""
import numpy as np

from .earth import OMEGA_IE, OMEGA_IE_VEC, gravity_ecef, rot_z, so3_exp


def mechanize_step(C, v, r, f, w, dt):
    """Advance (C_b_e, v_eb_e, r_eb_e) by one IMU interval."""
    # rot_z(w_ie dt) = C_i^e(t+dt) C_e^i(t) ~ I - W_ie dt  (Groves 5.25)
    C_new = rot_z(OMEGA_IE * dt) @ C @ so3_exp(w * dt)
    C_mid = rot_z(OMEGA_IE * dt / 2.0) @ C @ so3_exp(w * dt / 2.0)
    a = C_mid @ f + gravity_ecef(r) - 2.0 * np.cross(OMEGA_IE_VEC, v)
    v_new = v + a * dt
    r_new = r + 0.5 * (v + v_new) * dt
    return C_new, v_new, r_new


def mechanize(t, f, w, C0, v0, r0, bias_f=None, bias_w=None):
    """Run the mechanization over IMU samples.

    t : (N,) sample times (s); f, w : (N, 3) specific force (m/s^2) and angular
    rate (rad/s) in the body frame, sample k applying over [t[k], t[k+1]).
    bias_f, bias_w : optional constant bias estimates subtracted from f, w.
    Returns C (N, 3, 3), v (N, 3), r (N, 3).
    """
    n = len(t)
    C = np.empty((n, 3, 3))
    v = np.empty((n, 3))
    r = np.empty((n, 3))
    C[0], v[0], r[0] = C0, v0, r0
    bf = np.zeros(3) if bias_f is None else np.asarray(bias_f)
    bw = np.zeros(3) if bias_w is None else np.asarray(bias_w)
    for k in range(n - 1):
        C[k + 1], v[k + 1], r[k + 1] = mechanize_step(
            C[k], v[k], r[k], f[k] - bf, w[k] - bw, t[k + 1] - t[k])
    return C, v, r
