"""IMU and odometry synthesis along a reference trajectory (paper Eq. imu).

TEXBAT contains RF samples only, so the inertial and odometric measurements
are synthesized from the reference trajectory:

  1. `static_trajectory` / `trajectory_from_positions` build the true state
     (C_b_e, v_eb_e, r_eb_e) at the IMU rate. For the dynamic case, the
     velocity is the derivative of a cubic spline through the reference
     positions, the position is the trapezoidal integral of that velocity,
     and the attitude is level (roll 0) with yaw and pitch along the velocity.
  2. `ideal_imu` computes the error-free specific force and angular rate as
     the exact inverse of corenav.nav.ins.mechanize_step, so mechanizing the
     ideal data reproduces the trajectory to round-off.
  3. `simulate` adds turn-on offsets, Gauss-Markov in-run biases, and white
     noise with the parameters of configs/imu_grades.yaml, and generates the
     odometer speed o_k = h_o(x_k) + U^o_k (velocity projected on the body x
     axis).
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import CubicSpline

from ..nav.earth import (OMEGA_IE, OMEGA_IE_VEC, C_n_e, ecef_to_geodetic,
                         euler_to_C_b_n, gravity_ecef, rot_z, so3_exp, so3_log)

G0 = 9.80665                      # standard gravity for ug/mg conversions
DEG = np.pi / 180.0
CONFIG = Path(__file__).resolve().parents[2] / "configs" / "imu_grades.yaml"


# ------------------------------------------------------------------- types
@dataclass
class Trajectory:
    """True navigation state at the IMU sample times."""
    t: np.ndarray        # (N,) s
    C_b_e: np.ndarray    # (N, 3, 3)
    v: np.ndarray        # (N, 3) ECEF velocity, m/s
    r: np.ndarray        # (N, 3) ECEF position, m


@dataclass
class ImuGrade:
    """Per-axis error parameters in SI units."""
    name: str
    gyro_white_std_rtHz: float     # rad/s/sqrt(Hz)
    gyro_bias_instab: float        # rad/s
    gyro_offset_std: float         # rad/s
    accel_white_std_rtHz: float    # m/s^2/sqrt(Hz)
    accel_bias_instab: float       # m/s^2
    accel_offset_std: float        # m/s^2
    bias_corr_time_s: float
    odo_noise_std: float           # m/s


@dataclass
class SensorData:
    """Synthesized measurements and the true error terms used to make them."""
    t_imu: np.ndarray
    f: np.ndarray                  # measured specific force (N, 3), m/s^2
    w: np.ndarray                  # measured angular rate (N, 3), rad/s
    bias_f: np.ndarray             # true accelerometer bias (N, 3)
    bias_w: np.ndarray             # true gyro bias (N, 3)
    t_odo: np.ndarray
    odo: np.ndarray                # measured longitudinal speed, m/s
    odo_true: np.ndarray
    meta: dict = field(default_factory=dict)

    def save(self, path):
        np.savez_compressed(path, **{k: getattr(self, k) for k in (
            "t_imu", "f", "w", "bias_f", "bias_w", "t_odo", "odo", "odo_true")},
            meta=np.array(yaml.safe_dump(self.meta)))


# ------------------------------------------------------------ configuration
def load_config(path=CONFIG):
    with open(path) as fh:
        return yaml.safe_load(fh)


def load_grade(name, path=CONFIG, overrides=None):
    """Read a grade from the YAML file and convert it to SI units.

    `overrides` may set any raw YAML key (grade or model section); it exists
    for unit tests and sensitivity studies, not for the paper's runs.
    """
    cfg = load_config(path)
    raw = dict(cfg["grades"][name])
    raw.update(cfg["model"])
    raw.update(overrides or {})
    missing = [k for k, v in raw.items() if v is None]
    if missing:
        raise ValueError(
            f"IMU grade '{name}': parameters not yet verified: {missing}. "
            f"Fill them in {path} from a cited source.")
    return ImuGrade(
        name=name,
        gyro_white_std_rtHz=raw["gyro_noise_density_dps_rtHz"] * DEG,
        gyro_bias_instab=raw["gyro_bias_instability_dph"] * DEG / 3600.0,
        gyro_offset_std=raw["gyro_offset_3sigma_dps"] * DEG / 3.0,
        accel_white_std_rtHz=raw["accel_noise_density_ug_rtHz"] * 1e-6 * G0,
        accel_bias_instab=raw["accel_bias_instability_ug"] * 1e-6 * G0,
        accel_offset_std=raw["accel_offset_3sigma_mg"] * 1e-3 * G0 / 3.0,
        bias_corr_time_s=float(raw["bias_corr_time_s"]),
        odo_noise_std=float(raw["odo_noise_std_mps"]),
    )


# -------------------------------------------------------------- trajectories
def static_trajectory(r_ecef, duration, rate_hz=100.0, yaw=0.0, t0=0.0):
    """Stationary, level antenna/vehicle at r_ecef with heading `yaw` (rad)."""
    n = int(round(duration * rate_hz)) + 1
    t = t0 + np.arange(n) / rate_hz
    r_ecef = np.asarray(r_ecef, dtype=float)
    lat, lon, _ = ecef_to_geodetic(r_ecef)
    C = C_n_e(lat, lon) @ euler_to_C_b_n(0.0, 0.0, yaw)
    return Trajectory(t=t, C_b_e=np.broadcast_to(C, (n, 3, 3)).copy(),
                      v=np.zeros((n, 3)), r=np.broadcast_to(r_ecef, (n, 3)).copy())


def trajectory_from_positions(t_ref, r_ref, rate_hz=100.0, hold_speed=0.5):
    """Smooth vehicle trajectory through reference ECEF positions.

    t_ref (M,), r_ref (M, 3): reference epochs and positions (e.g. the
    RTS-smoothed clean-dynamic solution). The spline is fitted in the local
    ENU frame of the first point, which is an exact linear map of ECEF.
    """
    t_ref = np.asarray(t_ref, dtype=float)
    r_ref = np.asarray(r_ref, dtype=float)
    lat0, lon0, _ = ecef_to_geodetic(r_ref[0])
    R = C_n_e(lat0, lon0)                       # NED(origin) -> ECEF, constant
    local = (r_ref - r_ref[0]) @ R              # NED coordinates of the origin frame
    spline = CubicSpline(t_ref, local, axis=0, bc_type="natural")

    n = int(np.floor((t_ref[-1] - t_ref[0]) * rate_hz)) + 1
    t = t_ref[0] + np.arange(n) / rate_hz
    v = spline(t, 1) @ R.T                      # ECEF velocity
    dt = np.diff(t)
    r = np.empty((n, 3))
    r[0] = r_ref[0] + spline(t[0]) @ R.T
    r[1:] = r[0] + np.cumsum(0.5 * (v[1:] + v[:-1]) * dt[:, None], axis=0)

    # Attitude: level, yaw and pitch along the velocity in the local NED frame.
    lat, lon, _ = ecef_to_geodetic(r)
    Cne = C_n_e(lat, lon)
    v_n = np.einsum("kji,kj->ki", Cne, v)       # C_e_n v
    speed_h = np.hypot(v_n[:, 0], v_n[:, 1])
    yaw = np.arctan2(v_n[:, 1], v_n[:, 0])
    pitch = np.arctan2(-v_n[:, 2], speed_h)
    moving = speed_h >= hold_speed
    if not moving.any():
        yaw[:] = 0.0
        pitch[:] = 0.0
    else:
        idx = np.where(moving, np.arange(n), 0)
        np.maximum.accumulate(idx, out=idx)
        first = np.argmax(moving)
        idx[:first] = first
        yaw, pitch = yaw[idx], pitch[idx]
    C = Cne @ euler_to_C_b_n(np.zeros(n), pitch, yaw)
    return Trajectory(t=t, C_b_e=C, v=v, r=r)


# ---------------------------------------------------------------- ideal IMU
def ideal_imu(traj):
    """Error-free (f, w), the exact inverse of ins.mechanize_step.

    Sample k applies over [t[k], t[k+1]); the last sample repeats the previous
    one so that the arrays have the length of the trajectory.
    """
    C, v, r, t = traj.C_b_e, traj.v, traj.r, traj.t
    dt = np.diff(t)
    Rz = np.stack([rot_z(OMEGA_IE * d) for d in dt])
    # C[k+1] = Rz C[k] exp(w dt)  =>  exp(w dt) = C[k]^T Rz^T C[k+1]
    dC = np.einsum("kji,klj,klm->kim", C[:-1], Rz, C[1:])
    w = so3_log(dC) / dt[:, None]
    Rz_half = np.stack([rot_z(OMEGA_IE * d / 2.0) for d in dt])
    C_mid = Rz_half @ C[:-1] @ so3_exp(w * dt[:, None] / 2.0)
    acc = (v[1:] - v[:-1]) / dt[:, None]
    coriolis = 2.0 * np.cross(OMEGA_IE_VEC, v[:-1])
    f_e = acc - gravity_ecef(r[:-1]) + coriolis
    f = np.einsum("kji,kj->ki", C_mid, f_e)     # C_mid^T f_e
    return np.vstack([f, f[-1:]]), np.vstack([w, w[-1:]])


def longitudinal_speed(traj):
    """h_o(x): velocity projected on the body x axis."""
    return np.einsum("kj,kj->k", traj.C_b_e[:, :, 0], traj.v)


# --------------------------------------------------------- error synthesis
def _gauss_markov(rng, n, dt, sigma, tau):
    """First-order Gauss-Markov process, stationary from the first sample."""
    phi = np.exp(-dt / tau)
    q = sigma * np.sqrt(1.0 - phi**2)
    x = np.empty((n, 3))
    x[0] = sigma * rng.standard_normal(3)
    e = q * rng.standard_normal((n - 1, 3))
    for k in range(n - 1):
        x[k + 1] = phi * x[k] + e[k]
    return x


def simulate(traj, grade, seed, odo_rate_hz=10.0):
    """Synthesize IMU and odometer measurements along `traj`.

    The random stream depends only on `seed`; use a different seed per run.
    """
    rng = np.random.default_rng(seed)
    f_true, w_true = ideal_imu(traj)
    n = len(traj.t)
    dt = float(np.median(np.diff(traj.t)))

    bias_w = grade.gyro_offset_std * rng.standard_normal(3) + _gauss_markov(
        rng, n, dt, grade.gyro_bias_instab, grade.bias_corr_time_s)
    bias_f = grade.accel_offset_std * rng.standard_normal(3) + _gauss_markov(
        rng, n, dt, grade.accel_bias_instab, grade.bias_corr_time_s)
    # A noise density N (unit/sqrt(Hz)) sampled at 1/dt gives std N/sqrt(dt).
    noise_w = grade.gyro_white_std_rtHz / np.sqrt(dt) * rng.standard_normal((n, 3))
    noise_f = grade.accel_white_std_rtHz / np.sqrt(dt) * rng.standard_normal((n, 3))

    step = max(1, int(round(1.0 / (odo_rate_hz * dt))))
    idx = np.arange(0, n, step)
    odo_true = longitudinal_speed(traj)[idx]
    odo = odo_true + grade.odo_noise_std * rng.standard_normal(len(idx))

    return SensorData(
        t_imu=traj.t.copy(), f=f_true + bias_f + noise_f, w=w_true + bias_w + noise_w,
        bias_f=bias_f, bias_w=bias_w, t_odo=traj.t[idx], odo=odo, odo_true=odo_true,
        meta={"grade": grade.name, "seed": int(seed), "imu_dt": dt,
              "odo_rate_hz": float(odo_rate_hz), "params": grade.__dict__.copy()})
