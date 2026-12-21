"""Integrity (Table VII, Fig. 5), response selection, and ablations (Table VIII)
over all CoReNav epochs of Protocols P1 (TEXBAT) and P2 (adaptive attacks).

  python scripts/aggregate_integrity.py --p-ir 1e-3 --p-fa 1e-3 --al 5 10 20

Protection level (Sec. IV-E), from the quantities run_p1.py logs per epoch:
  HPL = kappa_IR(2) sqrt(lambda_max(Sigma^cf_h)) + sqrt(zeta_det) sigma_max(S_h C^{1/2}),
with P_IR replaced by P_IR / N_c, N_c = n_sat + 2, and
  tau_T = s * chi^2_dof(1 - p_fa),
s calibrated so that the innovation test of CoReNav on the attack-free
recordings (P1 runs of cleanStatic and cleanDynamic, file time >= 80 s, epochs
with a trusted update) alarms at rate p_fa. CoReNav issues its solution when
there is no alert and HPL <= AL, and abstains otherwise. Epochs before file
time 80 s (inside the flows' training window) are not evaluated.

Metrics (Sec. V-B): MI = issued and err > HPL; HMI = issued and err > AL;
availability = issued; necessary abstention = abstained and the uncertified
solution had err > AL. "w/o certification" issues every epoch.

Response selection (Eq. astar), evaluated with the logged estimates:
  actions: counterfactual recovery (cf), inertial fallback (ins), safe stop.
  J(cf) = 2 lambda_max(Sigma^cf_h) (bound on its expected squared error),
  J(ins) = 2 lambda_max(P^in_h) + ||p_ins - p_cf||^2 (squared distance to the
  counterfactual posterior mean plus its spread); PL(ins) = kappa_IR(2)
  sqrt(lambda_max(P^in_h)); the safe stop has PL = 0 and cost `stop_cost`.
  a* = argmin over {a : PL(a) <= AL} of J(a) + gamma 1{a != a*_{k-1}}.
Reported: realised mean squared horizontal error of the issued solution,
mission continuity (fraction of epochs not in safe stop) and switches per
minute, against the fixed policies "always cf" and "always ins" (each falling
back to the safe stop when its own PL exceeds AL).
"""
import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import corenav.paths as _paths  # noqa: E402
from corenav.certify.pl import zeta_det  # noqa: E402

OBS = _paths.OBS
SCEN = ["ds1", "ds2", "ds3", "ds4", "ds5", "ds6", "ds7", "ds8"]


def files(tag=""):
    """P1 scenario runs and P2 attack runs of a variant (tag '' = full CoReNav)."""
    p1 = [f for s in SCEN for f in glob.glob(str(OBS / s / f"p1_{s}{tag}_s[0-9]*.parquet"))]
    p2 = [f for f in glob.glob(str(OBS / "clean*" / "p1_clean*_p3_*.parquet"))
          if re.search(r"_r[\d.]+" + re.escape(tag) + r"_s\d+\.parquet$", f)]
    return p1, p2


def onsets():
    import yaml
    y = yaml.safe_load(open(ROOT / "configs/onsets.yaml"))["onsets"]
    return {s: float(y[s].get("sample", y[s]["obs_gnsssdr"])["file_s"]) for s in SCEN}


ONSET = onsets()


def load(fs, protocol):
    out = []
    for f in fs:
        d = pd.read_parquet(f)
        if "onset_ft" not in d:
            d["onset_ft"] = ONSET[d.recording.iloc[0]]
        d = d[d.method.isin(["corenav", "ins_fb"])]
        d = d[d.ft >= 80.0].copy()
        d["protocol"], d["file"] = protocol, Path(f).name
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def tau_scale(p_fa):
    fs = glob.glob(str(OBS / "clean*" / "p1_clean*_s[0-9]*.parquet"))
    fs = [f for f in fs if re.search(r"p1_clean(Static|Dynamic)_s\d+\.parquet$", f)]
    d = pd.concat([pd.read_parquet(f) for f in fs])
    d = d[(d.method == "corenav") & (d.ft >= 80.0) & (d.dof > 0)]
    r = (d["T"] / chi2.ppf(1.0 - p_fa, d.dof)).to_numpy()
    return max(1.0, float(np.quantile(r, 1.0 - p_fa))), len(r)


def add_pl(g, p_ir, p_fa, scale, pl="anchor"):
    g = g.copy()
    p = p_ir / (g.nsat + 2)
    k2 = np.sqrt(chi2.ppf(1.0 - p, 2))
    dof = g.dof.fillna(0).astype(int)
    tauT = scale * chi2.ppf(1.0 - p_fa, dof.clip(lower=1))
    cache = {}
    z = []
    for d, tt, pp in zip(dof, tauT, p):
        key = (d, round(tt, 6), round(pp, 12))
        if key not in cache:
            cache[key] = zeta_det(int(d), float(tt), float(pp)) if d > 0 else 0.0
        z.append(cache[key])
    g["k2"] = k2
    g["hpl"] = k2 * np.sqrt(g.lam2.clip(lower=0)) + np.sqrt(np.array(z)) * g.smax2.fillna(0)
    g["alert"] = (dof > 0) & (g["T"] > tauT)
    g["err"] = np.hypot(g.en, g.ee)
    g["hpl_single"] = g["hpl"]
    if "in_lam2" in g:
        # Inertial-anchor level: |p_cf - p_in| + kappa sqrt(lambda_max(P^in_h)).
        # By the triangle inequality it bounds the error for any sequence of
        # shifts of the trusted observables after k0 (only the inertial
        # prediction, which uses no GNSS channel after k0, must be consistent).
        # It depends on the trusted set only through the observed difference, so
        # no N_c correction: kappa at P_IR itself (paper Eq. pl, horizontal form).
        k_anc = np.sqrt(chi2.ppf(1.0 - p_ir, 2))
        anc = np.hypot(g.en - g.in_en, g.ee - g.in_ee) + k_anc * np.sqrt(g.in_lam2.clip(lower=0))
        g["hpl_anchor"] = anc
        if pl == "anchor":
            g["hpl"] = anc.where(anc.notna(), g["hpl"])
    return g


def integrity(c, al):
    issued = (~c.alert) & (c.hpl <= al)
    abst = ~issued
    return {"AL": al, "n": len(c), "MI_rate": float(np.mean(issued & (c.err > c.hpl))),
            "HMI_rate": float(np.mean(issued & (c.err > al))),
            "availability": float(np.mean(issued)), "abstention_rate": float(np.mean(abst)),
            "necessary_abstentions": float(np.mean(c.err[abst] > al)) if abst.any() else np.nan,
            "HMI_rate_uncertified": float(np.mean(c.err > al))}


def response(c, i, al, gamma, stop_cost):
    """c: CoReNav rows, i: INS-FB rows of the same run, aligned on t."""
    m = c.merge(i[["t", "en", "ee", "lam2"]], on="t", suffixes=("", "_in"))
    pl_in = m.k2 * np.sqrt(m.lam2_in.clip(lower=0))
    d2 = (m.en - m.en_in) ** 2 + (m.ee - m.ee_in) ** 2
    # Eq. (Ja): every action is scored against the same particles of the
    # counterfactual posterior, so J(cf) = tr Sigma^cf_h and
    # J(ins) = tr Sigma^cf_h + |p_cf - p_in|^2 (2 lambda_max as the trace proxy).
    # (Earlier versions used the inertial variance for J(ins): a different
    # reference distribution, which made the costs cross at random.)
    J = {"cf": 2 * m.lam2.to_numpy(), "ins": (2 * m.lam2 + d2).to_numpy(), "stop": np.full(len(m), stop_cost)}
    ok = {"cf": ((~m.alert) & (m.hpl <= al)).to_numpy(), "ins": (pl_in <= al).to_numpy(),
          "stop": np.ones(len(m), bool)}
    err2 = {"cf": (m.en**2 + m.ee**2).to_numpy(), "ins": (m.en_in**2 + m.ee_in**2).to_numpy()}
    # Eq. (astar) with hysteresis: a feasible action replaces the current one
    # once its cost advantage, accumulated since the last switch, exceeds gamma
    # (a CUSUM on J(cur) - J(a)); an infeasible current action is replaced at
    # once by the cheapest feasible one. The one-step rule
    # J(a) + gamma 1{a != a*_{k-1}} locked onto fallback after a forced switch
    # whenever the per-epoch advantage stayed below gamma.
    acts = ("cf", "ins", "stop")
    cur, R, sel = None, dict.fromkeys(acts, 0.0), []
    for k in range(len(m)):
        feas = [a_ for a_ in acts if ok[a_][k]]
        if cur is None or cur not in feas:
            cur = min(feas, key=lambda a_: J[a_][k])
            R = dict.fromkeys(acts, 0.0)
        else:
            for a_ in acts:
                R[a_] = max(0.0, R[a_] + J[cur][k] - J[a_][k]) if (a_ in feas and a_ != cur) else 0.0
            b = max(acts, key=lambda a_: R[a_])
            if R[b] > gamma:
                cur, R = b, dict.fromkeys(acts, 0.0)
        sel.append(cur)
    sel = np.array(sel)
    minutes = len(m) * 0.1 / 60.0
    res = {}
    for name, s in (("adaptive", sel), ("always_cf", np.where(ok["cf"], "cf", "stop")),
                    ("always_ins", np.where(ok["ins"], "ins", "stop"))):
        moving = s != "stop"
        e2 = np.array([err2[a][k] if a != "stop" else np.nan for k, a in enumerate(s)])
        res[name] = {"mse_issued": float(np.nanmean(e2)) if moving.any() else np.nan,
                     "continuity": float(np.mean(moving)),
                     "switches_per_min": float(np.sum(s[1:] != s[:-1]) / max(minutes, 1e-9))}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p-ir", type=float, default=1e-3)
    ap.add_argument("--p-fa", type=float, default=1e-3)
    ap.add_argument("--al", type=float, nargs="+", default=[5.0, 10.0, 20.0])
    ap.add_argument("--al-ablation", type=float, default=None, help="AL for Table VIII (default: middle AL)")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--stop-cost", type=float, default=100.0, help="m^2")
    ap.add_argument("--pl", choices=["anchor", "single"], default="anchor",
                    help="certified level: inertial anchor (sound for multi-epoch shifts) or the "
                         "single-epoch b_max level of Eq. (pl)")
    a = ap.parse_args()
    out = _paths.RESULTS
    (out / "tables").mkdir(parents=True, exist_ok=True)
    scale, n_cal = tau_scale(a.p_fa)
    notes = [f"P_IR = {a.p_ir:g}, p_fa = {a.p_fa:g}, N_c = n_sat + 2",
             f"tau_T scale s = {scale:.3f} from {n_cal} attack-free CoReNav epochs",
             f"protection level: {a.pl}"]
    variants = {"full": "", "L0": "_abl_L0", "norefilter": "_abl_norefilter", "nolatch": "_abl_nolatch",
                "noattr": "_abl_noattr", "nocc": "_abl_nocc"}
    all_c = {}
    for v, tag in variants.items():
        p1, p2 = files(tag)
        if not p1 and not p2:
            continue
        d = pd.concat([load(p1, "P1"), load(p2, "P2")], ignore_index=True)
        c = add_pl(d[d.method == "corenav"], a.p_ir, a.p_fa, scale, a.pl)
        i = d[d.method == "ins_fb"]
        all_c[v] = (c, i)
        notes.append(f"{v}: {len(p1)} P1 runs, {len(p2)} P2 runs, {len(c)} epochs")
    c, i = all_c["full"]
    c[["err", "hpl"]].rename(columns={"err": "err_m", "hpl": "pl_m"}).to_csv(out / "integrity.csv", index=False)
    T = pd.DataFrame([integrity(c, al) for al in a.al])
    T.to_csv(out / "integrity_metrics.csv", index=False)
    per_proto = pd.DataFrame([{**integrity(g, al), "protocol": p} for p, g in c.groupby("protocol") for al in a.al])
    per_proto.to_csv(out / "integrity_metrics_by_protocol.csv", index=False)
    # Table VII rows
    fmt = lambda x: "0" if x == 0 else (f"{x:.1e}" if x < 1e-2 else f"{100 * x:.1f}")
    rows = [("MI rate", "MI_rate", lambda x: "0" if x == 0 else f"{x:.1e}"),
            ("HMI rate", "HMI_rate", lambda x: "0" if x == 0 else f"{x:.1e}"),
            (r"Availability (\%)", "availability", lambda x: f"{100 * x:.1f}"),
            (r"Abstention rate (\%)", "abstention_rate", lambda x: f"{100 * x:.1f}"),
            (r"Necessary abstentions (\%)", "necessary_abstentions",
             lambda x: r"\tv" if not np.isfinite(x) else f"{100 * x:.1f}")]
    tex = [f"{lab:27s}& " + " & ".join(f(T.loc[j, col]) for j in range(len(T))) + r" \\" for lab, col, f in rows]
    (out / "tables" / "tab_res_integrity_rows.tex").write_text("\n".join(tex) + "\n")
    # Response selection, per run, then averaged
    R = []
    for al in a.al:
        for f, g in c.groupby("file"):
            r = response(g.sort_values("t"), i[i.file == f].sort_values("t"), al, a.gamma, a.stop_cost)
            for pol, v in r.items():
                R.append({"AL": al, "file": f, "policy": pol, **v})
    R = pd.DataFrame(R)
    R.to_csv(out / "response_runs.csv", index=False)
    Rs = R.groupby(["AL", "policy"])[["mse_issued", "continuity", "switches_per_min"]].mean().reset_index()
    Rs.to_csv(out / "response_summary.csv", index=False)
    # Ablations (Table VIII): H-RMSE after the onset, mean over runs, and HMI rate
    al_ab = a.al_ablation or a.al[len(a.al) // 2]
    # The ablation variants are run with seed 0 only, so the full method is
    # compared on the same seed-0 runs.
    s0 = lambda x: x[x.file.str.endswith("_s0.parquet")]
    A = []
    for v, (cv, _) in all_c.items():
        cv = s0(cv) if v == "full" else cv
        rm = {}
        for proto in ("P1", "P2"):
            g = cv[cv.protocol == proto]
            rr = []
            for f, gf in g.groupby("file"):
                aft = gf[gf.ft >= gf.onset_ft.iloc[0]]
                rr.append(np.sqrt(np.mean(aft.err**2)))
            rm[proto] = float(np.mean(rr)) if rr else np.nan
        A.append({"variant": v, "h_rmse_P1": rm["P1"], "h_rmse_P2": rm["P2"],
                  "HMI_rate": integrity(cv, al_ab)["HMI_rate"]})
    cs = s0(c).copy()
    cs["hpl"] = cs["hpl_single"]          # per-epoch level (single-epoch b_max), same runs
    A.append({"variant": "single_epoch_pl", "h_rmse_P1": A[0]["h_rmse_P1"], "h_rmse_P2": A[0]["h_rmse_P2"],
              "HMI_rate": integrity(cs, al_ab)["HMI_rate"], "MI_rate": integrity(cs, al_ab)["MI_rate"]})
    A.append({"variant": "nocert", "h_rmse_P1": A[0]["h_rmse_P1"], "h_rmse_P2": A[0]["h_rmse_P2"],
              "HMI_rate": integrity(s0(c), al_ab)["HMI_rate_uncertified"]})
    pd.DataFrame(A).to_csv(out / "ablation.csv", index=False)
    (out / "integrity_notes.txt").write_text("\n".join(notes) + f"\nablation AL = {al_ab}\n")
    with pd.option_context("display.width", 200):
        print(T.to_string(index=False)); print(per_proto.to_string(index=False))
        print(Rs.to_string(index=False)); print(pd.DataFrame(A).to_string(index=False))
    print("\n".join(notes))


if __name__ == "__main__":
    main()
