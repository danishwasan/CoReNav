"""Tightly coupled error-state EKF in the ECEF frame: the navigation filter Pi.

Nominal state (corenav.nav.ins conventions):
  C (C_b_e), v, r (ECEF), b_a, b_g (IMU biases), b (m), d (m/s) receiver
  clock bias and drift, and a clone (r_c, b_c) of the position and clock bias
  at the previous GNSS epoch (stochastic cloning), which the time-differenced
  carrier phase (TDCP) needs because it depends on x_k and x_{k-1}:
    dPhi^s_k = m^Phi(x_k, xi^s_k) - m^Phi(x_{k-1}, xi^s_{k-1}) + noise.
  Differencing removes the carrier-phase ambiguity, so no ambiguity states.
  The clock (b, d) is the carrier clock, which TDCP and Doppler observe. The
  code clock differs from it by c (m), with rate c_dot (m/s), observed only by
  the pseudorange: rho = m^rho(x) + c + ...  (cleanDynamic: the satellite-
  common code-minus-carrier drifts ~ -5 cm/s, 21 m over 400 s; cleanStatic:
  no trend). b is initialised from SPP (code), so c starts at 0.
  Optionally (measurement.rho_gm), one first-order Gauss-Markov pseudorange
  error eps^s per satellite (shaping filter for the time-correlated multipath
  of the real residuals): rho = m^rho(x) + eps^s + white,
  eps' = -eps/tau + w, stationary variance a_gm^2 (1 + 1/sin^2 el).
Error state, truth minus estimate, with C_true = exp([phi x]) C_est:
  dx = [phi(3), dv(3), dr(3), db_a(3), db_g(3), db, dd, dr_c(3), db_c, dc, dc_dot,
        deps^s ...]

Continuous error dynamics (derived from the mechanization of ins.py):
  phi' = -W_ie phi - C db_g - C n_g
  dv'  = -[(C f) x] phi - 2 W_ie dv + G dr - C db_a - C n_a
  dr'  = dv
  db'  = w_b       (random walk; see `_bias_rw_psd`)
  db_clk' = dd + w_clk,   dd' = w_d,   dr_c' = 0,   db_c' = 0,
  dc' = dc_dot + w_c,   dc_dot' = w_cdot
with G = -mu/|r|^3 (I - 3 r r^T/|r|^2) the gravitation gradient.

The filter exposes what the paper needs: the one-step prediction
(x_bar_k, P_k = P_{k|k-1}) before an update, and the innovation nu_k, its
covariance C_k, H_k, R_k, and K_k of the update, from which the
certification computes S_k = [I_3 0] K_k (the rows of K for dr).
"""
import copy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from ..io.rinex import C as C_LIGHT
from ..models import physics
from .earth import MU, OMEGA_IE_VEC, skew, so3_exp
from .ins import mechanize_step

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "ekf.yaml"

PHI, V, R, BA, BG = (slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), slice(12, 15))
CB, CD = 15, 16
N_BASE = 17
CLR, CLB = slice(17, 20), 20          # clone of (r, b) at the previous GNSS epoch
CC, CCR = 21, 22                      # code-minus-carrier clock offset (m) and rate (m/s)
N_STATE = 23
_SRC = np.r_[6:9, CB]                 # rows copied into the clone
_CL = np.r_[17:20, CLB]
W_IE = skew(OMEGA_IE_VEC)


def load_config(path=CONFIG):
    with open(path) as fh:
        return yaml.safe_load(fh)


@dataclass
class UpdateInfo:
    """Everything the certification and the baselines need from one update."""
    t: float
    labels: list            # (kind, prn) per measurement row
    z: np.ndarray           # measurements
    h: np.ndarray           # predicted measurements at the prior
    H: np.ndarray           # Jacobian w.r.t. the error state
    R: np.ndarray           # measurement noise covariance
    nu: np.ndarray          # innovation z - h
    S: np.ndarray           # innovation covariance C_k = H P H^T + R
    K: np.ndarray           # Kalman gain
    P_prior: np.ndarray     # P_{k|k-1}
    x_prior: dict           # nominal state before the update
    T: float = field(default=np.nan)   # nu^T C^-1 nu

    @property
    def dof(self):
        return len(self.nu)

    @property
    def S_pos(self):
        """[I_3 0] K_k: position sensitivity to a shift of the measurements."""
        return self.K[R]



def is_resync_event(t, rows, last_full_t, arc_start_t, min_gap):
    """True if epoch t follows a GNSS-SDR receiver-time re-synchronisation.

    The event is an observables gap after which every channel restarts. The
    gap is counted from the last epoch with at least 4 pseudoranges, and a
    channel counts as restarted if its current arc began after that epoch:
    channels do not always come back at the same epoch (in TEXBAT ds8 one
    channel returns 0.1 s before the others).
    """
    if last_full_t is None or not rows or t - last_full_t <= min_gap:
        return False
    return all(arc_start_t.get(o.prn, -np.inf) > last_full_t for o in rows)

class NavFilter:
    def __init__(self, grade, cfg=None):
        """grade: corenav.sim.imu.ImuGrade (the filter's IMU error model)."""
        self.cfg = cfg or load_config()
        self.grade = grade
        self.C = np.eye(3)
        self.v = np.zeros(3)
        self.r = np.zeros(3)
        self.ba = np.zeros(3)
        self.bg = np.zeros(3)
        self.b = 0.0
        self.d = 0.0
        self.r_c, self.b_c = np.zeros(3), 0.0
        self.cc, self.ccr = 0.0, 0.0
        self.prev = {}                # prn -> (phi, SatState) at the cloned epoch
        self.gm = {}                  # prn -> index of eps^s in the error state
        self.gm_val = {}              # prn -> eps^s (m)
        self.gm_var = {}              # prn -> stationary variance at the last elevation
        self.P = np.zeros((N_STATE, N_STATE))
        self.t = None

    # ------------------------------------------------------------ set-up
    def initialize(self, t, C, v, r, b, d, att_sigma=None, vel_sigma=None,
                   pos_sigma=None):
        ini = self.cfg["init"]
        g = self.grade
        self.t, self.C, self.v, self.r = t, np.array(C), np.array(v), np.array(r)
        self.b, self.d = float(b), float(d)
        self.cc, self.ccr = 0.0, 0.0
        self.ba, self.bg = np.zeros(3), np.zeros(3)
        self.prev = {}
        # The initial fix is a full epoch: a resync right after it (ds6: 0.4 s
        # later, every channel restarting) must be recognised as one.
        self.last_full_t, self.arc_start_t = t, {}
        self.gm, self.gm_val, self.gm_var = {}, {}, {}
        att = np.deg2rad(np.asarray(att_sigma if att_sigma is not None else ini["att_sigma_deg"], float))
        P = np.zeros((N_STATE, N_STATE))
        # Attitude sigmas are given in NED (roll, pitch, yaw); map to ECEF.
        from .earth import C_n_e, ecef_to_geodetic
        lat, lon, _ = ecef_to_geodetic(self.r)
        Cne = C_n_e(lat, lon)
        P[PHI, PHI] = Cne @ np.diag(att**2) @ Cne.T
        P[V, V] = np.eye(3) * (vel_sigma if vel_sigma is not None else ini["vel_sigma_mps"]) ** 2
        P[R, R] = np.eye(3) * (pos_sigma if pos_sigma is not None else ini["pos_sigma_m"]) ** 2
        P[BA, BA] = np.eye(3) * (g.accel_offset_std**2 + g.accel_bias_instab**2)
        P[BG, BG] = np.eye(3) * (g.gyro_offset_std**2 + g.gyro_bias_instab**2)
        P[CB, CB] = ini["clock_bias_sigma_m"] ** 2
        P[CD, CD] = ini["clock_drift_sigma_mps"] ** 2
        P[CCR, CCR] = ini.get("code_carrier_rate_sigma_mps", 0.0) ** 2
        self.P = P
        self._clone()

    def copy(self):
        return copy.deepcopy(self)

    @property
    def n(self):
        return self.P.shape[0]

    def state(self):
        """Nominal state as a dict of copies (for logging and x_bar)."""
        return {"t": self.t, "C": self.C.copy(), "v": self.v.copy(), "r": self.r.copy(),
                "ba": self.ba.copy(), "bg": self.bg.copy(), "b": self.b, "d": self.d,
                "r_c": self.r_c.copy(), "b_c": self.b_c, "cc": self.cc, "ccr": self.ccr,
                "eps": dict(self.gm_val)}

    # -------------------------------------------------------- propagation
    def _bias_rw_psd(self, sigma):
        # Random-walk approximation of the Gauss-Markov in-run bias of the
        # simulator: PSD 2 sigma^2 / tau (conservative over one recording).
        return 2.0 * sigma**2 / self.grade.bias_corr_time_s

    def propagate(self, f_meas, w_meas, dt):
        """Propagate nominal state and covariance over one IMU interval."""
        if dt <= 0:
            return
        f = f_meas - self.ba
        w = w_meas - self.bg
        C0, r0 = self.C, self.r
        self.C, self.v, self.r = mechanize_step(self.C, self.v, self.r, f, w, dt)
        self.b += self.d * dt
        self.cc += self.ccr * dt
        self.t += dt

        n = self.n
        F = np.zeros((n, n))
        F[PHI, PHI] = -W_IE
        F[PHI, BG] = -C0
        F[V, PHI] = -skew(C0 @ f)
        F[V, V] = -2.0 * W_IE
        rn = np.linalg.norm(r0)
        F[V, R] = -MU / rn**3 * (np.eye(3) - 3.0 * np.outer(r0, r0) / rn**2)
        F[V, BA] = -C0
        F[R, V] = np.eye(3)
        F[CB, CD] = 1.0
        F[CC, CCR] = 1.0
        tau = self.cfg["measurement"].get("rho_gm_tau_s")
        for prn, i in self.gm.items():
            F[i, i] = -1.0 / tau
            self.gm_val[prn] *= np.exp(-dt / tau)
        Phi = np.eye(n) + F * dt

        g = self.grade
        q = np.zeros(n)
        q[PHI] = g.gyro_white_std_rtHz**2
        q[V] = g.accel_white_std_rtHz**2
        q[BA] = self._bias_rw_psd(g.accel_bias_instab)
        q[BG] = self._bias_rw_psd(g.gyro_bias_instab)
        pr = self.cfg["process"]
        q[CB] = pr["clock_bias_psd"]
        q[CD] = pr["clock_drift_psd"]
        q[CC] = pr.get("code_carrier_psd", 0.0)
        q[CCR] = pr.get("code_carrier_rate_psd", 0.0)
        for prn, i in self.gm.items():
            q[i] = 2.0 * self.gm_var[prn] / tau
        self.P = Phi @ self.P @ Phi.T + np.diag(q * dt)
        self.last_Phi = Phi                   # for diagnostics and linear analyses

    # ------------------------------------------------------------ updates
    def _correct(self, dx):
        self.C = so3_exp(dx[PHI]) @ self.C
        self.v = self.v + dx[V]
        self.r = self.r + dx[R]
        self.ba = self.ba + dx[BA]
        self.bg = self.bg + dx[BG]
        self.b += dx[CB]
        self.d += dx[CD]
        self.r_c = self.r_c + dx[CLR]
        self.b_c += dx[CLB]
        self.cc += dx[CC]
        self.ccr += dx[CCR]
        for prn, i in self.gm.items():
            self.gm_val[prn] += dx[i]

    def _kalman(self, H, R_, z, h, labels, t, gate=None):
        x_prior, P_prior = self.state(), self.P.copy()
        nu = z - h
        S = H @ self.P @ H.T + R_
        Sinv = np.linalg.inv(S)
        K = self.P @ H.T @ Sinv
        info = UpdateInfo(t=t, labels=labels, z=z, h=h, H=H, R=R_, nu=nu, S=S, K=K,
                          P_prior=P_prior, x_prior=x_prior, T=float(nu @ Sinv @ nu))
        if gate is not None and not gate(info):
            return info
        I_KH = np.eye(self.n) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_ @ K.T
        self._correct(K @ nu)
        return info

    def _clone(self, phases=None):
        """Clone (r, b) and their covariance; remember this epoch's phases.

        phases: dict prn -> (phi, SatState) of the satellites whose TDCP may be
        formed at the next GNSS epoch.
        """
        self.r_c, self.b_c = self.r.copy(), self.b
        P = self.P
        P[_CL, :] = P[_SRC, :]
        P[:, _CL] = P[:, _SRC]
        self.prev = dict(phases or {})

    def _add_gm(self, prn, var):
        n = self.n
        P = np.zeros((n + 1, n + 1))
        P[:n, :n] = self.P
        P[n, n] = var
        self.P = P
        self.gm[prn], self.gm_val[prn], self.gm_var[prn] = n, 0.0, var

    def _drop_gm(self, prn):
        i = self.gm.pop(prn)
        self.gm_val.pop(prn)
        self.gm_var.pop(prn)
        keep = [j for j in range(self.n) if j != i]
        self.P = self.P[np.ix_(keep, keep)]
        self.gm = {p: (j if j < i else j - 1) for p, j in self.gm.items()}

    def _maybe_resync_clock(self, t, rows, sats):
        """Re-initialise the clock bias after a receiver time re-synchronisation.

        GNSS-SDR re-synchronises its receiver time after an observables gap
        (no valid channel), which shifts every pseudorange by the same large
        amount. This is a receiver event, so the trigger is the event itself
        (see `is_resync_event`), never the size of the common-mode shift: a
        consistent time push by a spoofer also shifts all pseudoranges
        together and must reach the mechanism-shift test.
        Returns the applied clock change (m), 0 if there is no event, or None
        if the epoch is part of an event but fewer than 4 channels are back
        (the caller then skips the epoch).
        """
        starts = self.__dict__.setdefault("arc_start_t", {})
        for o in rows:
            if getattr(o, "lli", 0) == 1:
                starts[o.prn] = t
        if not is_resync_event(t, rows, getattr(self, "last_full_t", None), starts,
                               self.cfg["measurement"].get("resync_min_gap_s", 0.15)):
            if sum(np.isfinite(o.rho) for o in rows) >= 4:
                self.last_full_t = t
            return 0.0
        res = [o.rho - physics.m_rho(self.r, self.b + self.cc, sats[o.prn]) for o in rows
               if np.isfinite(o.rho)]
        if len(res) < 4:
            return None                         # too few channels back yet: skip the epoch
        self.last_full_t = t
        jump = float(np.median(res))
        self.b += jump
        self.P[CB, :] = 0.0
        self.P[:, CB] = 0.0
        self.P[CB, CB] = self.cfg["init"]["clock_bias_sigma_m"] ** 2
        self.resync_events = getattr(self, "resync_events", []) + [(t, jump)]
        return jump

    def satellite_states(self, t, prns, eph, iono=None):
        self._eph, self._iono = eph, iono       # kept for re-computation after a clock resync
        return {prn: s for prn in prns
                if (s := physics.satellite_state(eph, prn, t, self.r, self.b, iono)) is not None}

    def gnss_update(self, t, obs, sats, use=("rho", "rhodot", "tdcp"), gate=None, noise=None,
                    skip=None):
        """Update with one epoch of observables.

        obs: DataFrame rows (prn, rho, rhodot, phi, lli) of the satellites to
        use (e.g. the trusted set T_k, or counterfactual observables);
        sats: dict prn -> SatState at this epoch (from `satellite_states`).
        A TDCP row is formed for a satellite that was also passed at the
        previous GNSS epoch, without a cycle slip (lli = 0) in between.
        noise: optional {(kind, prn): (mu, var)} from FlowNoise.prepare; a row
        found there uses h + mu and variance var instead of the white model.
        skip: optional set of (kind, prn) rows withheld from this update (gross
        errors found by the shift test); the phase is still stored for TDCP.
        Returns an UpdateInfo, or None if no measurement was usable.
        """
        m = self.cfg["measurement"]
        mask = np.deg2rad(m["el_mask_deg"])
        skip = skip or set()
        rows = [o for o in obs.itertuples() if o.prn in sats and sats[o.prn].el >= mask]
        jump = self._maybe_resync_clock(t, rows, sats)
        if jump is None:
            return None
        if jump:
            # No TDCP across the event: a channel that came back before the
            # others has no new-arc flag here, and its carrier phase does not
            # follow the clock step (TEXBAT ds8, TOW 477934.4: one such row
            # moved the state by 119 km).
            self.prev = {}
        if jump and getattr(self, "_eph", None) is not None:
            # xi^s depends on the clock through the light-time iteration:
            # recompute it with the re-synchronised clock bias.
            sats = self.satellite_states(t, [o.prn for o in rows], self._eph, self._iono)
            rows = [o for o in rows if o.prn in sats and sats[o.prn].el >= mask]
        self.last_gnss_t = t
        self.last_sats = sats
        gm_on = "rho" in use and m.get("rho_gm", False)
        if gm_on:
            present = {o.prn for o in rows if np.isfinite(o.rho)}
            for prn in [p for p in self.gm if p not in present]:
                self._drop_gm(prn)
            for o in rows:
                if not np.isfinite(o.rho):
                    continue
                v_gm = m["rho_gm_sigma_a_m"] ** 2 * (1.0 + 1.0 / max(np.sin(sats[o.prn].el), 0.1) ** 2)
                if o.prn in self.gm and o.lli:
                    self._drop_gm(o.prn)                 # tracking restart: new error process
                if o.prn not in self.gm:
                    self._add_gm(o.prn, v_gm)
                self.gm_var[o.prn] = v_gm
        H, z, h, var, labels = [], [], [], [], []
        n = self.n
        for o in rows:
            s = sats[o.prn]
            u = physics.unit_sat_to_platform(self.r, s)
            se2 = max(np.sin(s.el), 0.1) ** 2
            if "rho" in use and np.isfinite(o.rho) and ("rho", o.prn) not in skip:
                row = np.zeros(n); row[R] = u; row[CB] = 1.0; row[CC] = 1.0
                hr = physics.m_rho(self.r, self.b + self.cc, s)
                if gm_on:
                    row[self.gm[o.prn]] = 1.0
                    hr += self.gm_val[o.prn]
                H.append(row); z.append(o.rho); h.append(hr)
                a_rho = m["rho_white_sigma_a_m"] if gm_on else m["rho_sigma_a_m"]
                var.append(a_rho ** 2 * (1.0 + 1.0 / se2)); labels.append(("rho", o.prn))
            in_lock = not getattr(o, "lock", np.nan) < m.get("carrier_lock_min", -np.inf)
            if "rhodot" in use and np.isfinite(o.rhodot) and in_lock and ("rhodot", o.prn) not in skip:
                row = np.zeros(n); row[V] = u; row[CD] = 1.0
                H.append(row); z.append(o.rhodot); h.append(physics.m_rhodot(self.r, self.v, self.d, s))
                var.append(m["rhodot_sigma_a_mps"] ** 2 * (1.0 + 1.0 / se2)); labels.append(("rhodot", o.prn))
            if ("tdcp" in use and np.isfinite(o.phi) and not o.lli and o.prn in self.prev and in_lock
                    and ("tdcp", o.prn) not in skip
                    and getattr(o, "cn0", np.inf) >= m.get("tdcp_cn0_min_dbhz", -np.inf)):
                phi0, s0 = self.prev[o.prn]
                u0 = physics.unit_sat_to_platform(self.r_c, s0)
                row = np.zeros(n); row[R] = u; row[CB] = 1.0; row[CLR] = -u0; row[CLB] = -1.0
                H.append(row); z.append(o.phi - phi0)
                h.append(physics.m_phi(self.r, self.b, s) - physics.m_phi(self.r_c, self.b_c, s0))
                var.append(m["tdcp_sigma_a_m"] ** 2 * (1.0 + 1.0 / se2)); labels.append(("tdcp", o.prn))
        if noise:
            for i, lab in enumerate(labels):
                if lab in noise:
                    mu, v = noise[lab]
                    h[i] += mu
                    var[i] = v
        info = None
        if H:
            info = self._kalman(np.array(H), np.diag(var), np.array(z), np.array(h), labels, t, gate)
        self._clone({o.prn: (o.phi, sats[o.prn]) for o in rows if np.isfinite(o.phi)})
        return info

    def odo_update(self, speed, sigma):
        """Odometer: o = e1^T C^T v (paper Eq. imu, h_o)."""
        e1C = self.C[:, 0]                       # C e1 (body x axis in ECEF)
        H = np.zeros((1, self.n))
        H[0, V] = e1C
        H[0, PHI] = e1C @ skew(self.v)           # e1^T C^T [v x]
        return self._kalman(H, np.array([[sigma**2]]), np.array([speed]),
                            np.array([e1C @ self.v]), [("odo", 0)], self.t)

    def nhc_update(self, sigma):
        """Non-holonomic constraint of a land platform: zero lateral and
        vertical body-frame velocity, o_j = e_j^T C^T v = 0 (j = 2, 3), applied
        at the odometer epochs. Like the odometer, it uses no GNSS channel, so
        it also aids the inertial reference of the shift test. Without it the
        lateral velocity error is unbounded and a 5-min outage drifted by
        200-300 m on the static TEXBAT scenarios (2026-12-18)."""
        H = np.zeros((2, self.n))
        h = np.zeros(2)
        for j, col in enumerate((1, 2)):
            eC = self.C[:, col]
            H[j, V] = eC
            H[j, PHI] = eC @ skew(self.v)
            h[j] = eC @ self.v
        return self._kalman(H, np.eye(2) * sigma**2, np.zeros(2), h, [("nhc", 0), ("nhc", 1)], self.t)

    # ------------------------------------------------------------ outputs
    def position_cov(self):
        return self.P[R, R]


# ------------------------------------------------------------ time stepping
class SensorStream:
    """Feeds IMU samples and odometer readings to filters in time order."""

    def __init__(self, data):
        self.d = data
        self.k = 0               # index of the IMU sample containing the current time

    # Times are absolute GPS seconds (~1e9), where float64 resolves ~1.2e-7 s,
    # so comparisons use a 1-us tolerance (all sensor grids are >= 1 ms).
    EPS = 1e-6

    def advance(self, filt, t_end, odo=True, odo_sigma=None):
        """Propagate `filt` from filt.t to t_end, applying odometer updates."""
        d, eps = self.d, self.EPS
        t_imu, t_odo = d.t_imu, d.t_odo
        odo_sigma = odo_sigma if odo_sigma is not None else filt.grade.odo_noise_std
        if not hasattr(self, "j"):
            self.j = int(np.searchsorted(t_odo, filt.t + eps))   # next odometer reading
        while filt.t < t_end - eps:
            while self.k + 1 < len(t_imu) and t_imu[self.k + 1] <= filt.t + eps:
                self.k += 1
            k = self.k
            t_next = t_imu[k + 1] if k + 1 < len(t_imu) else np.inf
            while self.j < len(t_odo) and t_odo[self.j] <= filt.t + eps:
                self.j += 1
            t_o = t_odo[self.j] if (odo and self.j < len(t_odo)) else np.inf
            t_stop = min(t_next, t_end, t_o)
            filt.propagate(d.f[k], d.w[k], t_stop - filt.t)
            filt.t = t_stop                      # avoid round-off drift
            if odo and abs(t_stop - t_o) < eps:
                filt.odo_update(d.odo[self.j], odo_sigma)
                nhc = filt.cfg.get("motion", {})
                if nhc.get("nhc", False):
                    filt.nhc_update(nhc["nhc_sigma_mps"])
                self.j += 1
