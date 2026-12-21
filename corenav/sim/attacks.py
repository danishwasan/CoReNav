"""Adaptive spoofing attacks injected into real attack-free GPS L1 observables
(Protocol P3, reduced scope: TEXBAT cleanStatic / cleanDynamic, GPS only).

The attacker controls the code, carrier and Doppler of the spoofed satellites
consistently (carrier-aligned), as in Eqs. (attack) and (push): a spoofed
position offset dp(t) and clock offset db(t) shift satellite s by
    d rho^s = u^s . dp + db,   d phi^s = d rho^s,   d rhodot^s = u^s . dv + d(db)/dt,
with u^s the unit vector from the satellite to the receiver (the Jacobian of
m^rho with respect to the position).

Profiles (paper Sec. V-B):
  1 position_push   all satellites, horizontal ramp at `rate` m/s
  2 time_push       all satellites, clock ramp at `rate` m/s
  3 meaconing       all satellites, common delay `delay_m` plus the geometry of
                    a re-broadcast antenna `offset_m` away (a step at onset)
  4 subset          position push on half of the satellites (GPS-only stand-in
                    for the single-constellation attack)
  5 inertia_drift   all satellites, horizontal offset equal to the 1-sigma
                    horizontal envelope of the inertial-only prediction since
                    the onset (the attacker knows the IMU grade)
  6 defense_aware   white-box: at every epoch the shift of the trusted
                    observables that maximises ||S_k Delta|| subject to
                    Delta^T C_k^-1 Delta <= min(zeta_det, 2 kappa0) (it stays
                    below the innovation test and adds at most kappa0 per
                    epoch to the CUSUM in expectation); carrier offsets are
                    accumulated so the TDCP rows carry the chosen shift.
"""
import numpy as np

from ..models import physics

PROFILES = ["position_push", "time_push", "meaconing", "subset", "inertia_drift", "defense_aware"]


class Attack:
    def __init__(self, profile, onset_t, rate=1.0, delay_m=300.0, offset_m=300.0,
                 heading_deg=45.0, margin=0.9):
        assert profile in PROFILES, profile
        self.profile, self.t_on, self.rate = profile, onset_t, rate
        self.delay_m, self.offset_m, self.margin = delay_m, offset_m, margin
        self.h = np.deg2rad(heading_deg)
        self.sigma_curve = None                     # (t, sigma_h) for inertia_drift
        self.phi_off = {}                           # prn -> accumulated carrier offset (defense_aware)
        self.subset = None
        self.applied = []
        self._r_prev = None                         # true position at the previous epoch (alignment)
        self._e0 = None                             # prediction error at the onset (alignment)

    def _dir_ecef(self, r_true):
        from ..nav import earth
        lat, lon, _ = earth.ecef_to_geodetic(r_true)
        Cne = earth.C_n_e(lat, lon)
        return Cne @ np.array([np.cos(self.h), np.sin(self.h), 0.0])

    def offsets(self, t, r_true):
        """(dp, dv, db, ddb) of the non-adaptive profiles at time t."""
        dt = t - self.t_on
        z3 = np.zeros(3)
        if dt <= 0:
            return z3, z3, 0.0, 0.0
        e = self._dir_ecef(r_true)
        if self.profile in ("position_push", "subset"):
            return e * self.rate * dt, e * self.rate, 0.0, 0.0
        if self.profile == "time_push":
            return z3, z3, self.rate * dt, self.rate
        if self.profile == "meaconing":
            return e * self.offset_m, z3, self.delay_m, 0.0
        if self.profile == "inertia_drift":
            tc, sc = self.sigma_curve
            s = np.interp(dt, tc, sc)
            ds = np.interp(dt + 0.05, tc, sc) - np.interp(dt - 0.05, tc, sc)
            return e * s, e * ds / 0.1, 0.0, 0.0
        raise ValueError(self.profile)

    def prepare_inertia_curve(self, filt, sensors, t_end, step=0.1):
        """1-sigma horizontal envelope of an inertial-only prediction started
        from `filt` (the attacker's model of the victim's inertial reference)."""
        from ..nav import earth
        from ..nav.ekf import R, SensorStream
        F = filt.copy()
        st = SensorStream(sensors)
        st.k = max(int(np.searchsorted(sensors.t_imu, F.t + st.EPS, side="right")) - 1, 0)
        lat, lon, _ = earth.ecef_to_geodetic(F.r)
        Cen = earth.C_n_e(lat, lon).T
        ts, ss = [0.0], [0.0]
        t0 = F.t
        p0 = Cen[:2] @ F.P[R, R] @ Cen[:2].T
        l0 = float(np.max(np.linalg.eigvalsh(p0)))
        t = t0
        while t < t_end:
            t = min(t + step, t_end)
            st.advance(F, t)
            Ph = Cen[:2] @ F.P[R, R] @ Cen[:2].T
            ts.append(t - t0)
            ss.append(np.sqrt(max(float(np.max(np.linalg.eigvalsh(Ph))) - l0, 0.0)))
        self.sigma_curve = (np.array(ts), np.array(ss))

    def apply(self, t, rows, r_true, eph):
        """Spoofed copy of one epoch's rows (non-adaptive profiles)."""
        if t <= self.t_on:
            return rows
        rows = rows.copy()
        if self.subset is None:
            prns = sorted(int(p) for p in rows.prn)
            self.subset = set(prns[: max(1, len(prns) // 2)]) if self.profile == "subset" else None
        dp, dv, db, ddb = self.offsets(t, r_true)
        for i, o in enumerate(rows.itertuples()):
            if self.subset is not None and int(o.prn) not in self.subset:
                continue
            s = physics.satellite_state(eph, int(o.prn), t, r_true, 0.0)
            if s is None:
                continue
            u = physics.unit_sat_to_platform(r_true, s)
            d_rho = float(u @ dp) + db
            d_rr = float(u @ dv) + ddb
            j = rows.index[i]
            rows.loc[j, "rho"] += d_rho
            rows.loc[j, "phi"] += d_rho
            rows.loc[j, "rhodot"] += d_rr
        return rows

    def apply_defense_aware(self, t, rows, pred, sats, use, zeta_det_fn, kappa0, truth=None,
                            hold=False):
        """White-box per-epoch worst-case shift against the trusted filter's
        prediction `pred` (NavFilter copy at x_bar_k, P_k).

        truth = (r_true, v_true): the attacker aligns its observables with the
        bias it has already built into the victim's prediction (shift D + H e,
        e the position, velocity and cloned-position error of the prediction
        relative to its error at the onset), so the innovation shift is
        exactly D and the earlier bias is not pulled back by the filter. The
        clock error is not aligned (the receiver clock is unknown to it).
        hold: the victim's consistency check against the inertial reference
        is close to its threshold; the attacker then keeps the bias it has
        (alignment only) and adds no new shift."""
        from ..certify.pl import worst_case_shift
        rows = rows.copy()
        for p, off in self.phi_off.items():                # carrier offsets persist
            rows.loc[rows.prn == p, "phi"] += off
        if t <= self.t_on:
            return rows
        f = pred.copy()
        info = f.gnss_update(t, rows, sats, use=use, gate=lambda _: False)
        if info is None or info.dof == 0:
            return rows
        zeta = 0.0 if hold else self.margin * min(zeta_det_fn(info.dof), 2.0 * kappa0)
        D = worst_case_shift(info.S_pos, info.S, zeta) if zeta > 0 else np.zeros(info.dof)
        if truth is not None:
            from ..nav.ekf import CLR, R, V
            r_true, v_true = truth
            er, ev = pred.r - r_true, pred.v - v_true
            if self._e0 is None:
                self._e0 = (er.copy(), ev.copy())
            e = np.zeros(info.H.shape[1])           # the update may add multipath states
            e[R] = er - self._e0[0]
            e[V] = ev - self._e0[1]
            if self._r_prev is not None:
                e[CLR] = (pred.r_c - self._r_prev) - self._e0[0]
            D = D + info.H @ e
            self._r_prev = np.array(r_true, float)
        for (kind, prn), d in zip(info.labels, D):
            sel = rows.prn == prn
            if kind == "rho":
                rows.loc[sel, "rho"] += d
            elif kind == "rhodot":
                rows.loc[sel, "rhodot"] += d
            elif kind == "tdcp":
                rows.loc[sel, "phi"] += d
                self.phi_off[prn] = self.phi_off.get(prn, 0.0) + d
        self.applied.append((t, float(np.linalg.norm(info.S_pos @ D)), zeta))
        return rows
