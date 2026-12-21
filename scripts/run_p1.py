"""Protocol P1 on one TEXBAT recording: CoReNav and the filter-based baselines.

  python scripts/run_p1.py ds4 --seed 0
  python scripts/run_p1.py cleanStatic --seed 0        # attack-free: clean reference, H0 statistics

One pass over the GNSS epochs runs, on the same observables and synthesized
IMU/odometry:
  unprot    Pi on all observables
  gating    Pi with a per-observable chi^2_1 innovation gate
  raim_fde  Pi on the satellites kept by snapshot pseudorange RAIM-FDE
  raim_ins  Pi with innovation-based FDE (inertially coupled RAIM)
  ins_fb    the inertial prediction from k0 while the shift test is in alarm,
            Pi on all observables otherwise
  corenav   trusted filter (all observables up to k0, T_k after; re-filtered
            from k0 when S_A grows) + counterfactual recovery + certification

Per epoch and method it logs the position error in NED with respect to the
reference (static: the cleanStatic antenna position; dynamic: the cleanDynamic
reference trajectory), the clock states, and for corenav and ins_fb the
ingredients of the protection level (largest eigenvalues of the position
covariance, sigma_max(S_k C_k^{1/2}), T_k, dof), so that the PL, the
abstentions and the response selection can be evaluated afterwards for any
P_IR, tau_T, N_c and AL without re-running (scripts/aggregate_p1.py).
Output: ~/Datasets/TEXBAT_obs/<recording>/p1_<recording>_s<seed>.parquet
"""
import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import corenav.paths as _paths  # noqa: E402
from corenav.baselines.classic import gating_skip, raim_fde_exclude, raim_ins_exclude, skip_of  # noqa: E402
from corenav.detect.shift import FlowResidualModel, JointAttribution, ShiftDetector, epoch_residuals  # noqa: E402
from corenav.io.gnsssdr import read_observables              # noqa: E402
from corenav.io.rinex import SEC_PER_WEEK, read_nav           # noqa: E402
from corenav.models.gps import Ephemerides                    # noqa: E402
from corenav.nav import earth                                 # noqa: E402
from corenav.nav.ekf import R, NavFilter, SensorStream, load_config  # noqa: E402
from corenav.nav.spp import solve_epoch                       # noqa: E402
from corenav.recover.cf import ResidualGenerator, recover      # noqa: E402
from corenav.sim import imu                                   # noqa: E402

OBS = _paths.OBS
FLOW_ROOT = _paths.FLOWS
DYNAMIC = {"cleanDynamic", "ds5", "ds6"}
TEST_OVERRIDES = {"bias_corr_time_s": 300.0, "odo_noise_std_mps": 0.05}   # not in the datasheet; values used in the paper (Sec. V-C)
USE = ("rho", "rhodot", "tdcp")


def setup(recording, seed):
    run = OBS / recording
    eph_df, iono = read_nav(glob.glob(str(run / "*.*N"))[0])
    eph = Ephemerides(eph_df)
    obs = read_observables(run, int(eph_df.week.iloc[0]))
    off = obs.attrs["trk_time_offset_s"]
    dyn = recording in DYNAMIC
    base = "cleanDynamic" if dyn else "cleanStatic"
    rcfg = yaml.safe_load(open(ROOT / "configs/flows.yaml"))["recordings"][base]
    ref = None
    if dyn:
        ref = pd.read_parquet(OBS / base / rcfg["ref_traj"])
        obs = obs[(obs.t >= ref.t.iloc[0]) & (obs.t <= ref.t.iloc[-1])]
    t0 = s0 = None
    for t, g in obs.groupby("t"):
        s0 = solve_epoch(eph, t, g, iono)
        if s0 is not None and len(s0["res"]) >= 5 and np.max(np.abs(s0["res"])) < 100.0:
            t0 = t
            break
    epochs = np.sort(obs.t.unique())
    grade = imu.load_grade("scha63t", overrides=TEST_OVERRIDES)
    if dyn:
        sel = ref[ref.t >= t0 - 1e-6]
        traj = imu.trajectory_from_positions(sel.t.to_numpy(), sel[["x", "y", "z"]].to_numpy())
        tt, X = ref.t.to_numpy(), ref[["x", "y", "z"]].to_numpy()
        truth = lambda t: np.array([np.interp(t, tt, X[:, i]) for i in range(3)])
    else:
        r_ref = np.array(rcfg["ref_ecef_m"])
        traj = imu.static_trajectory(r_ref, epochs[-1] - t0, t0=t0)
        truth = lambda t: r_ref
    sens = imu.simulate(traj, grade, seed=seed)
    cfg = load_config()
    cfg["measurement"].update(cfg.get("recordings", {}).get(base, {}))
    filt = NavFilter(grade, cfg)
    filt.initialize(t0, traj.C_b_e[0], traj.v[0], s0["p"], s0["b"], s0["d"])
    rng = np.random.default_rng(seed)
    filt.C = earth.so3_exp(-rng.multivariate_normal(np.zeros(3), filt.P[0:3, 0:3])) @ filt.C
    return dict(obs=obs[obs.t > t0], eph=eph, iono=iono, off=off, dyn=dyn, base=base, rcfg=rcfg,
                sens=sens, cfg=cfg, filt=filt, truth=truth, t0=t0)


def ned_err(r, r_true):
    lat, lon, _ = earth.ecef_to_geodetic(r_true)
    Cne = earth.C_n_e(lat, lon)
    return Cne.T @ (r - r_true), Cne.T


def n_usable(F, rows, sats):
    """Number of satellites in `rows` that F.gnss_update would use (in view, above the mask)."""
    mask = np.deg2rad(F.cfg["measurement"]["el_mask_deg"])
    return sum(1 for p in set(int(q) for q in rows.prn) if p in sats and sats[p].el >= mask)


def eig_terms(P_pos, Cen):
    lam3 = float(np.max(np.linalg.eigvalsh(0.5 * (P_pos + P_pos.T))))
    Ph = Cen[:2] @ P_pos @ Cen[:2].T
    lam2 = float(np.max(np.linalg.eigvalsh(0.5 * (Ph + Ph.T))))
    return lam3, lam2


def smax_terms(info, Cen):
    """sigma_max(S C^{1/2}) for 3-D and horizontal position (b_max = sqrt(zeta) * this)."""
    if info is None or info.dof == 0:
        return 0.0, 0.0
    L = np.linalg.cholesky(info.S)
    S = info.S_pos
    return float(np.linalg.norm(S @ L, 2)), float(np.linalg.norm(Cen[:2] @ S @ L, 2))


def rows_df(ep_rows):
    df = pd.DataFrame(ep_rows)
    return df.drop(columns=["Index"], errors="ignore")


def pre_onset_lags(det, prn, kind, L):
    """Residuals of (kind, prn) at the trusted posterior for the epochs up to
    k0, newest first (the pre-onset context of the residual generator)."""
    h = list(det.hist)
    k0 = det.k0 if det.k0 is not None else len(h) - 1
    out = []
    for i in range(k0, 0, -1):
        if len(out) >= L:
            break
        ep, prev = h[i], h[i - 1]
        if ep.post is None or prev.post is None:
            break
        res = epoch_residuals(ep, prev, ep.post.r, ep.post.v, prev.post.r, det.cn0_min, det.lock_min)
        if kind not in res or prn not in res[kind]:
            break
        out.append(res[kind][prn])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--W", type=int, default=50)
    ap.add_argument("--kappa0", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=50.0)
    ap.add_argument("--tau0", type=float, default=10.0)
    ap.add_argument("--tau-joint", type=float, default=None,
                    help="default per dynamics class, above the maxima of the joint statistic on the "
                         "attack-free runs (five seeds, kappa0 = 1.5): static 18.5 -> 35, dynamic 55.7 -> 70")
    ap.add_argument("--clip-alpha", type=float, default=None,
                    help="robust CUSUM (default: 1e-3 for dynamic recordings, none for static)")
    ap.add_argument("--n-p", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=1e-3, help="false-alarm rate of the baseline tests")
    ap.add_argument("--no-refilter", action="store_true", help="ablation: do not re-filter from k0")
    ap.add_argument("--no-latch", action="store_true",
                    help="diagnostic: release a satellite when its statistic falls below tau")
    ap.add_argument("--no-consistency", action="store_true",
                    help="ablation: no consistency check of the recovered position against the inertial reference")
    ap.add_argument("--no-attribution", action="store_true",
                    help="ablation: a joint alarm excludes the whole constellation")
    ap.add_argument("--residuals", choices=["flow", "white"], default="flow")
    ap.add_argument("--flows-L0", action="store_true", help="ablation: flows without temporal context")
    ap.add_argument("--min-trusted", type=int, default=5,
                    help="after an alarm, skip the trusted update in an epoch with fewer trusted "
                         "satellites in view (above the mask) than this")
    ap.add_argument("--tag", default="")
    ap.add_argument("--max-s", type=float, default=None, help="stop after this many seconds (tests)")
    ap.add_argument("--attack", default=None, help="P3: inject an attack profile (corenav.sim.attacks)")
    ap.add_argument("--onset-file-s", type=float, default=150.0, help="P3 attack onset (file time)")
    ap.add_argument("--rate", type=float, default=1.0, help="P3 push rate (m/s)")
    ap.add_argument("--tau-scale", type=float, default=1.0,
                    help="P3 defense-aware attacker: assumed tau_T = scale * chi2_dof(1 - 1e-3)")
    a = ap.parse_args()
    clip_alpha = a.clip_alpha if a.clip_alpha is not None else (1e-3 if a.recording in DYNAMIC else None)
    if a.tau_joint is None:
        a.tau_joint = 70.0 if a.recording in DYNAMIC else 35.0

    S = setup(a.recording, a.seed)
    obs, eph, iono, sens, cfg, truth = S["obs"], S["eph"], S["iono"], S["sens"], S["cfg"], S["truth"]
    base = S["base"]
    m = cfg["measurement"]
    rho_sig = float(np.hypot(m["rho_gm_sigma_a_m"], m["rho_white_sigma_a_m"]))
    L_dir = "L0" if a.flows_L0 else "L5"         # ablation "w/o temporal context": L = 0 for every type
    model = FlowResidualModel(FLOW_ROOT / f"{base}_{L_dir}", env=S["rcfg"]["env"],
                              model_dirs={"tdcp": FLOW_ROOT / f"{base}_L0"})
    det = ShiftDetector(model, sens, cfg, W=a.W, kappa0=a.kappa0, tau=a.tau, tau0=a.tau0,
                        tau_joint=a.tau_joint, clip_alpha=clip_alpha)
    names = ["unprot", "gating", "raim_fde", "raim_ins", "trusted"]
    F = {n: S["filt"].copy() for n in names}
    ST = {n: SensorStream(sens) for n in names}
    rng = np.random.default_rng(10_000 + a.seed)
    if a.residuals == "flow":
        gen = ResidualGenerator({k: model.f[k] for k in ("rho", "rhodot")}, S["rcfg"]["env"], a.n_p, rng)
    else:
        from corenav.recover.cf import WhiteGenerator
        gen = WhiteGenerator({"rho": rho_sig, "rhodot": m["rhodot_sigma_a_mps"]}, a.n_p, rng)
    seeded = set()
    S_A_prev = set()
    latched, latched_all = set(), False
    attr = JointAttribution(det, alpha=a.alpha, attribute=not a.no_attribution)
    attack = None
    if a.attack:
        from corenav.certify.pl import zeta_det
        from corenav.sim.attacks import Attack
        assert a.recording in ("cleanStatic", "cleanDynamic"), "P3 attacks go into the clean recordings"
        ft0 = (obs.t.iloc[0] % SEC_PER_WEEK) - S["off"]
        attack = Attack(a.attack, obs.t.iloc[0] - ft0 + a.onset_file_s, rate=a.rate)
        zfn = lambda dof: zeta_det(dof, a.tau_scale * chi2.ppf(1 - 1e-3, dof), 1e-3)
        a.tag = f"_p3_{a.attack}_r{a.rate:g}" + a.tag
    cc_thr = float(chi2.ppf(1.0 - a.alpha, 2))   # consistency check, recovered vs inertial (horizontal)
    hz_prev, t_cc = 0.0, None
    log = []
    tic = time.time()
    t_first = None
    for t, rows in obs.groupby("t", sort=True):
        if t_first is None:
            t_first = t
        if a.max_s is not None and t - t_first > a.max_s:
            break
        r_true = truth(t)
        for n in names:
            ST[n].advance(F[n], t)
        prns = rows.prn.to_numpy()
        tc0 = time.perf_counter()
        sats = {"trusted": F["trusted"].satellite_states(t, prns, eph, iono)}
        lat_sats = time.perf_counter() - tc0
        sats.update({n: F[n].satellite_states(t, prns, eph, iono) for n in names if n != "trusted"})
        if attack is not None:
            if attack.profile == "defense_aware":
                rT = rows[~rows.prn.isin(S_A_prev)]
                rS = rows[rows.prn.isin(S_A_prev)]
                rT = attack.apply_defense_aware(t, rT, F["trusted"], sats["trusted"], USE, zfn, a.kappa0,
                                                truth=(r_true, (truth(t + 0.05) - truth(t - 0.05)) / 0.1),
                                                hold=hz_prev > 0.8 * cc_thr)
                rows = pd.concat([rT, rS]).sort_values("prn")
            else:
                if attack.profile == "inertia_drift" and attack.sigma_curve is None and t > attack.t_on:
                    attack.prepare_inertia_curve(F["trusted"], sens, float(obs.t.max()))
                rows = attack.apply(t, rows, r_true, eph)
        # ---------------- shift test (after the trusted prediction, before its update)
        # Online latency of CoReNav (P4): satellite states of the trusted filter,
        # shift test, attribution, re-filtering, trusted update, recovery and the
        # consistency test; excludes attack injection, truth and the baselines.
        tc1 = time.perf_counter()
        res = det.step(t, rows, sats["trusted"])
        S_det = set(int(p) for p in res["S_A"])
        # Latch. A flagged satellite stays excluded for the rest of the run, and
        # a joint alarm that attribution cannot resolve (below) excludes every
        # satellite, also those that rise later: as P^in grows the test loses power (Remark 1),
        # so a statistic that falls back below tau is not evidence that the
        # attack has ended (ds4: Gamma_J decayed from 3969 to 29 within 55 s of
        # the full capture, and the filter re-accepted the spoofer). The
        # reference epoch k0 is frozen from the first alarm on.
        if a.no_latch:
            S_A = S_det
        else:
            S_A, S_det = attr.update(res, prns)
            latched, latched_all = attr.latched, attr.all
            if S_det and det.freeze_at is None:
                det.freeze_at = t
        # ---------------- CoReNav: re-filter from k0 when S_A grows
        new = S_A - S_A_prev
        if new and not a.no_refilter and det.k0 is not None:
            h = list(det.hist)
            Ft = h[det.k0].post.copy()
            st = SensorStream(sens)
            st.k = max(int(np.searchsorted(sens.t_imu, Ft.t + st.EPS, side="right")) - 1, 0)
            for ep in h[det.k0 + 1:]:
                st.advance(Ft, ep.t)
                d = rows_df(ep.rows)
                # Exclude every satellite flagged so far, not only those in
                # view now: S_A holds the current satellites, and a flagged one
                # that has set re-entered through the replayed history (ds5,
                # 2026-12-18: the trusted clock followed the time push for 80 s).
                if a.no_latch:
                    keep = ~d.prn.isin(S_A)
                elif latched_all:
                    keep = np.zeros(len(d), bool)
                else:
                    keep = ~d.prn.isin(latched)
                if n_usable(Ft, d[keep], ep.sats) < a.min_trusted:
                    keep = np.zeros(len(d), bool)   # too few trusted channels (see below)
                Ft.gnss_update(ep.t, d[keep], ep.sats, use=USE)
                ep.post = Ft.copy()
            st.advance(Ft, t)
            F["trusted"], ST["trusted"] = Ft, st
            sats["trusted"] = Ft.satellite_states(t, prns, eph, iono)
        if not S_A:
            gen.reset()
            seeded = set()
        else:
            for p in S_A - seeded:
                for kind in ("rho", "rhodot"):
                    L = model.f[kind].L if a.residuals == "flow" else 0
                    if L:
                        gen.seed(kind, p, pre_onset_lags(det, p, kind, L))
                seeded.add(p)
        skip = None
        if clip_alpha is not None and res.get("dec"):
            zmax2 = float(chi2.ppf(1.0 - clip_alpha, 1))
            skip = {(d["kind"], d["prn"]) for d in res["dec"] if (d["nu"] / d["sd"]) ** 2 > zmax2}
        Ft = F["trusted"]
        pred = Ft.copy()
        rows_T, rows_S = rows[~rows.prn.isin(S_A)], rows[rows.prn.isin(S_A)]
        # Fewer than min_trusted trusted satellites in view: no update from them
        # this epoch; the epoch is processed as under a full capture (prediction
        # plus counterfactual observables). Four satellites give an exactly
        # determined snapshot, so neither a receiver clock resync estimated from
        # the trusted channels nor an undetected spoofed channel among them can be
        # checked (TEXBAT ds7, 2026-12-20: a resync with 4 trusted satellites moved
        # the estimate by 0.4-0.7 Mm for 2.7 s). Unlike a full capture this is not
        # latched: the trusted set is used again once enough satellites are in view.
        thin = bool(S_A) and n_usable(Ft, rows_T, sats["trusted"]) < a.min_trusted
        if thin:
            rows_T = rows_T.iloc[0:0]
        info_T = Ft.gnss_update(t, rows_T, sats["trusted"], use=USE, skip=skip)
        det.commit(Ft)
        e_ned, Cen = ned_err(Ft.r, r_true)
        rec = None
        if S_A:
            rec = recover(t, pred, Ft, rows_T, rows_S, sats["trusted"], gen, a.n_p, rng, use=USE)
        if rec is not None:
            r_cn, b_cn, cc_cn, Sig = rec["r_cf"], rec["b_cf"], rec["cc_cf"], rec["cov_pos"]
        else:
            r_cn, b_cn, cc_cn, Sig = Ft.r.copy(), Ft.b, Ft.cc, Ft.P[R, R].copy()
        lam3, lam2 = eig_terms(Sig, Cen)
        # ---------------- consistency of the recovered position with the inertial
        # reference (the causal path the attacker cannot reach after k0). Under no
        # shift of the trusted observables both are consistent and the recovered
        # estimate uses more information, so their difference has covariance
        # P^in - Sigma^cf (Hausman). A trusted set that drags the estimate away
        # over many epochs, each shift below the per-epoch tests, fails here; the
        # whole constellation is then excluded (latched, as a full capture).
        hz, in_cols = np.nan, {}
        if det.F_in is not None:
            Fi_ = det.F_in
            ei, _ = ned_err(Fi_.r, r_true)
            Pih = Cen[:2] @ Fi_.P[R, R] @ Cen[:2].T
            lmax_i = float(np.max(np.linalg.eigvalsh(0.5 * (Pih + Pih.T))))
            in_cols = {"in_en": ei[0], "in_ee": ei[1], "in_lam2": lmax_i}
            if S_A and not latched_all:
                dlt = Cen[:2] @ (r_cn - Fi_.r)
                w, Vd = np.linalg.eigh(0.5 * (Pih + Pih.T) - Cen[:2] @ Sig @ Cen[:2].T)
                Sd = Vd @ np.diag(np.maximum(w, 0.05 * lmax_i)) @ Vd.T
                hz = float(dlt @ np.linalg.solve(Sd, dlt))
                if hz > cc_thr and not a.no_consistency:
                    attr.all = True                # takes effect (re-filter) at the next epoch
                    t_cc = t if t_cc is None else t_cc
        hz_prev = 0.0 if not np.isfinite(hz) else hz
        lat_ms = 1e3 * (lat_sats + time.perf_counter() - tc1)
        sm3, sm2 = smax_terms(info_T, Cen)
        common = {"t": t, "nsat": len(prns), "nA": len(S_A), "GJ": res["GJ"],
                  "Gmax": max(res["Gamma"].values(), default=0.0), "ready": res["ready"],
                  "k0_t": res["k0_t"], "SA": ",".join(str(p) for p in sorted(S_A)),
                  "Sdet": ",".join(str(p) for p in sorted(S_det)), "all": latched_all, "GJr": attr.GJ_rest,
                  "thin": thin}
        e, _ = ned_err(r_cn, r_true)
        log.append({**common, "method": "corenav", "en": e[0], "ee": e[1], "ed": e[2], "b": b_cn, "cc": cc_cn,
                    "lam3": lam3, "lam2": lam2, "smax3": sm3, "smax2": sm2,
                    "T": np.nan if info_T is None else info_T.T, "dof": 0 if info_T is None else info_T.dof,
                    "nT": rows_T.prn.nunique(), "hz": hz, "lat_ms": lat_ms, **in_cols})
        log.append({**common, "method": "trusted", "en": e_ned[0], "ee": e_ned[1], "ed": e_ned[2],
                    "b": Ft.b, "cc": Ft.cc})
        # ---------------- INS-FB
        if S_A and det.F_in is not None:
            Fi = det.F_in
            e, _ = ned_err(Fi.r, r_true)
            l3, l2 = eig_terms(Fi.P[R, R], Cen)
            log.append({**common, "method": "ins_fb", "en": e[0], "ee": e[1], "ed": e[2], "b": Fi.b,
                        "cc": Fi.cc, "lam3": l3, "lam2": l2, "smax3": 0.0, "smax2": 0.0, "T": np.nan,
                        "dof": 0, "nT": 0})
        else:
            log.append({**log[-1], "method": "ins_fb", "lam3": lam3, "lam2": lam2, "smax3": sm3,
                        "smax2": sm2, "T": np.nan if info_T is None else info_T.T,
                        "dof": 0 if info_T is None else info_T.dof, "nT": rows_T.prn.nunique()})
            # (no alarm: INS-FB uses the nominal filter, which equals the trusted one here)
        # ---------------- baselines
        F["unprot"].gnss_update(t, rows, sats["unprot"], use=USE)
        g_skip = gating_skip(F["gating"], t, rows, sats["gating"], USE, a.alpha)
        F["gating"].gnss_update(t, rows, sats["gating"], use=USE, skip=g_skip)
        ex, ok = raim_fde_exclude(eph, t, rows, iono, a.alpha, sigma_a=rho_sig)
        F["raim_fde"].gnss_update(t, rows, sats["raim_fde"], use=USE, skip=skip_of(ex))
        ex_i = raim_ins_exclude(F["raim_ins"], t, rows, sats["raim_ins"], USE, a.alpha)
        F["raim_ins"].gnss_update(t, rows, sats["raim_ins"], use=USE, skip=skip_of(ex_i))
        for n, extra in (("unprot", {}), ("gating", {"n_excl": len(g_skip)}),
                         ("raim_fde", {"n_excl": len(ex), "raim_ok": ok}),
                         ("raim_ins", {"n_excl": len(ex_i)})):
            e, _ = ned_err(F[n].r, r_true)
            log.append({**common, "method": n, "en": e[0], "ee": e[1], "ed": e[2], "b": F[n].b,
                        "cc": F[n].cc, **extra})
        S_A_prev = S_A
    df = pd.DataFrame(log)
    df["ft"] = (df.t % SEC_PER_WEEK) - S["off"]
    df["recording"], df["seed"] = a.recording, a.seed
    if attack is not None:
        df["attack"], df["rate"], df["onset_ft"] = a.attack, a.rate, a.onset_file_s
    out = OBS / a.recording / f"p1_{a.recording}{a.tag}_s{a.seed}.parquet"
    df.to_parquet(out)
    toc = time.time() - tic
    n_ep = df.t.nunique()
    print(f"{a.recording} seed {a.seed}: {n_ep} epochs in {toc:.0f} s ({1e3 * toc / max(n_ep, 1):.1f} ms/epoch) -> {out}")
    after = df[df.nA > 0]
    print("first alarm: " + ("none" if after.empty else f"file {after.ft.min():.1f} s"))
    print("consistency check fired: " + ("no" if t_cc is None else
                                         f"file {float(df.ft[df.t == t_cc].iloc[0]):.1f} s"))
    for meth, g in df.groupby("method"):
        g = g[g.ft >= 80.0]
        h = np.hypot(g.en, g.ee)
        print(f"  {meth:9s} H-RMSE {np.sqrt(np.mean(h**2)):9.2f} m   max {h.max():9.2f} m")


if __name__ == "__main__":
    main()
