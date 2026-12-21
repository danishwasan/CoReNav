"""Aggregate the Protocol P1 runs (run_p1.py) into the paper's inputs.

  python scripts/aggregate_p1.py --p-ir 1e-3 --p-fa 1e-3 --al 5 10 20

Reads ~/Datasets/TEXBAT_obs/*/p1_<rec>_s<seed>.parquet and writes to
../Paper_CausalGNSS/results/:
  p1_errors.csv           per scenario, method and seed: horizontal RMSE, p95,
                          max (m) and code-clock RMSE (ns) after the onset
  p1_summary.csv          the same, mean and std over seeds
  tables/tab_res_texbat_rows.tex   the rows of Table V
  timeseries_ds6.csv      Fig. 3 input (seed 0)
  p1_integrity.csv        MI / HMI / availability / abstention per AL
  p1_calibration.txt      tau_T calibration and the settings used

Reference. Position: the cleanStatic antenna position (static scenarios) and
the cleanDynamic reference trajectory (dynamic), as logged by run_p1.py.
Clock: the code clock b + c of the attack-free filter (unprot) on the clean
recording at the same GPS time, after removing an offset and drift fitted
over the scenario's pre-onset window (the RF re-recorded scenarios have their
own front-end clock). The fit window and its residual are reported.

Integrity (Sec. V-E). PL is the inertial-anchor level of aggregate_integrity.add_pl:
HPL = ||p_cf - p_in||_h + kappa_IR(2) sqrt(lambda_max(P^in_h)), kappa at P_IR.
(Before 2026-12-20 this script used the single-epoch level
HPL = kappa_IR(2) sqrt(lambda_max(Sigma_h)) + sqrt(zeta_det) sigma_max(S_h C^{1/2}),
with P_IR / N_c, N_c = number of satellites + 2 (no exclusion, any single
exclusion, full exclusion: the trusted sets the detector produced).)
The alert uses tau_T = s * chi^2_dof(1 - p_fa), the scale s calibrated so that the innovation
test of CoReNav on the attack-free recordings (file time >= 80 s, outside the
flows' training window) alarms at rate p_fa. An epoch is issued when there is
no alert and HPL <= AL; otherwise CoReNav abstains.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
import corenav.paths as _paths  # noqa: E402
OBS = _paths.OBS
C_LIGHT = 299792458.0
SCEN = ["ds1", "ds2", "ds3", "ds4", "ds5", "ds6", "ds7", "ds8"]
CLEAN_OF = {s: ("cleanDynamic" if s in ("ds5", "ds6") else "cleanStatic") for s in SCEN}
METHODS = ["unprot", "gating", "raim_fde", "raim_ins", "ins_fb", "corenav"]
LABEL = {"unprot": "Unprot.", "gating": "Gating", "raim_fde": "RAIM-FDE", "raim_ins": "RAIM-INS",
         "ins_fb": "INS-FB", "corenav": r"\method"}


def onsets():
    y = yaml.safe_load(open(ROOT / "configs/onsets.yaml"))["onsets"]
    return {s: float(y[s].get("sample", y[s]["obs_gnsssdr"])["file_s"]) for s in SCEN}


def load(rec, tag=""):
    fs = sorted(glob.glob(str(OBS / rec / f"p1_{rec}{tag}_s[0-9]*.parquet")))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else None


def unwrap_resync(clk, thr=1.0e4):
    """Remove the receiver-time resync steps of GNSS-SDR (milliseconds, i.e.
    > 1e6 m) from a code-clock series in metres. A spoofer's time push moves the
    clock by at most 2 us (600 m) over minutes, so no attack produces a step
    above `thr` (10 km, 33 us) between consecutive epochs."""
    clk = np.asarray(clk, float)
    d = np.diff(clk, prepend=clk[0])
    d[~np.isfinite(d)] = 0.0
    return clk - np.cumsum(np.where(np.abs(d) > thr, d, 0.0))


def clock_truth(scen_df, clean_df, onset, seed, fit=(55.0, 5.0)):
    """Clean code clock at the scenario's GPS times, aligned by an offset+drift
    fit over [onset - fit[0], onset - fit[1]] file s of the scenario."""
    c = clean_df[(clean_df.method == "unprot") & (clean_df.seed == seed)].sort_values("t")
    s = scen_df[(scen_df.method == "unprot") & (scen_df.seed == seed)].sort_values("t")
    c_clk = unwrap_resync(c.b + c.cc)
    cc = np.interp(s.t, c.t, c_clk, left=np.nan, right=np.nan)
    w = (s.ft >= onset - fit[0]) & (s.ft <= onset - fit[1]) & np.isfinite(cc)
    d = unwrap_resync(s.b + s.cc) - cc
    A = np.c_[np.ones(w.sum()), s.t[w] - s.t[w].mean()]
    coef = np.linalg.lstsq(A, d[w], rcond=None)[0]
    resid = d[w] - A @ coef
    t_mean = s.t[w].mean()
    def truth(t):
        return np.interp(t, c.t, c_clk, left=np.nan, right=np.nan) + coef[0] + coef[1] * (t - t_mean)
    return truth, float(np.std(resid)), float(coef[1])


def calibrate_tau_scale(clean, p_fa):
    g = clean[(clean.method == "corenav") & (clean.ft >= 80.0) & (clean.dof > 0)]
    r = (g["T"] / chi2.ppf(1.0 - p_fa, g.dof)).to_numpy()
    return max(1.0, float(np.quantile(r, 1.0 - p_fa))), len(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p-ir", type=float, default=1e-3)
    ap.add_argument("--p-fa", type=float, default=1e-3)
    ap.add_argument("--al", type=float, nargs="+", default=[5.0, 10.0, 20.0])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(ROOT))
    from corenav.certify.pl import kappa_ir, zeta_det

    out = _paths.RESULTS
    (out / "tables").mkdir(parents=True, exist_ok=True)
    on = onsets()
    clean = {c: load(c, a.tag) for c in ("cleanStatic", "cleanDynamic")}
    # ------------------------------------------------ tau_T calibration
    cal = pd.concat([d for d in clean.values() if d is not None])
    scale, n_cal = calibrate_tau_scale(cal, a.p_fa)
    notes = [f"P_IR = {a.p_ir:g}, p_fa = {a.p_fa:g}, N_c = n_sat + 2",
             f"tau_T = {scale:.3f} * chi2_dof(1 - p_fa); scale from {n_cal} attack-free CoReNav epochs "
             f"(cleanStatic/cleanDynamic, file >= 80 s)"]

    sys.path.insert(0, str(ROOT / "scripts"))
    from aggregate_integrity import add_pl as add_pl_int

    def add_pl(g):
        # The paper's protection level (Eq. pl, horizontal): the inertial-anchor
        # level, shared with aggregate_integrity.py so that Fig. 3, Fig. 5 and
        # Table VII use one definition.
        return add_pl_int(g, a.p_ir, a.p_fa, scale, pl="anchor")

    rows, ints, ts = [], [], []
    for scen in SCEN:
        df = load(scen, a.tag)
        if df is None:
            print(f"{scen}: no runs")
            continue
        cl = clean[CLEAN_OF[scen]]
        for seed, g_s in df.groupby("seed"):
            truth = None
            if cl is not None and (cl.seed == seed).any():
                truth, fit_sd, drift = clock_truth(g_s, cl, on[scen], seed)
                notes.append(f"{scen} s{seed}: clock fit residual {fit_sd:.2f} m, drift {drift:.4f} m/s")
            for meth, g in g_s.groupby("method"):
                if meth not in METHODS:
                    continue
                g = g.sort_values("t").copy()
                g["clk"] = unwrap_resync(g.b + g.cc)
                aft = g[g.ft >= on[scen]]
                h = np.hypot(aft.en, aft.ee)
                r = {"scenario": scen, "method": meth, "seed": seed, "n": len(aft),
                     "h_rmse": float(np.sqrt(np.mean(h**2))), "h_p95": float(np.quantile(h, 0.95)),
                     "h_max": float(h.max())}
                if truth is not None:
                    e_b = (aft.clk - truth(aft.t)) / C_LIGHT * 1e9
                    e_b = e_b[np.isfinite(e_b)]
                    r["clk_rmse_ns"] = float(np.sqrt(np.mean(e_b**2))) if len(e_b) else np.nan
                rows.append(r)
            cn = add_pl(g_s[g_s.method == "corenav"])
            cn["scenario"] = scen
            cn["err"] = np.hypot(cn.en, cn.ee)
            ints.append(cn)
            if scen == "ds6" and seed == 0:
                for meth, g in g_s.groupby("method"):
                    if meth in ("unprot", "ins_fb", "corenav", "raim_fde"):
                        x = g.sort_values("t")
                        ts.append(pd.DataFrame({"t_s": x.ft - on[scen], "method": LABEL[meth].replace("\\method", "CoReNav"),
                                                "h_err_m": np.hypot(x.en, x.ee),
                                                "pl_m": cn.sort_values("t").hpl.to_numpy() if meth == "corenav" else np.nan}))
    E = pd.DataFrame(rows)
    E.to_csv(out / "p1_errors.csv", index=False)
    Sm = E.groupby(["scenario", "method"]).agg(["mean", "std"]).drop(columns=["seed", "n"], level=0)
    Sm.columns = [f"{a_}_{b_}" for a_, b_ in Sm.columns]
    Sm = Sm.reset_index()
    Sm.to_csv(out / "p1_summary.csv", index=False)
    # ------------------------------------------------ Table V rows
    tex = []
    for meth in METHODS:
        q = Sm[Sm.method == meth].set_index("scenario")
        f = lambda s, c, fmt: (fmt % q.loc[s, c]) if s in q.index and np.isfinite(q.loc[s, c]) else r"\tv"
        cells = [f"{f('ds1', 'h_rmse_mean', '%.1f')}/{f('ds1', 'clk_rmse_ns_mean', '%.0f')}",
                 f("ds4", "h_rmse_mean", "%.1f"), f("ds6", "h_rmse_mean", "%.1f")]
        cells += [f(s, "clk_rmse_ns_mean", "%.0f") for s in ("ds2", "ds3", "ds5", "ds7", "ds8")]
        tex.append(f"{LABEL[meth]:9s} & " + " & ".join(cells) + r" \\")
    (out / "tables" / "tab_res_texbat_rows.tex").write_text("\n".join(tex) + "\n")
    # ------------------------------------------------ Fig. 3 and Fig. 5 inputs
    if ts:
        pd.concat(ts).to_csv(out / "timeseries_ds6.csv", index=False)
    I = pd.concat(ints)
    aft = I[I.ft >= I.scenario.map(on)]
    # integrity.csv (Fig. 5, P1 and P2 epochs) is written by aggregate_integrity.py
    # ------------------------------------------------ integrity per AL
    res = []
    for al in a.al:
        for name, d in (("all", I), ("after_onset", aft)):
            issued = (~d.alert) & (d.hpl <= al)
            abst = ~issued
            res.append({"AL": al, "epochs": name, "n": len(d),
                        "MI_rate": float(np.mean(issued & (d.err > d.hpl))),
                        "HMI_rate": float(np.mean(issued & (d.err > al))),
                        "availability": float(np.mean(issued)),
                        "abstention_rate": float(np.mean(abst)),
                        "necessary_abstentions": float(np.mean(d.err[abst] > al)) if abst.any() else np.nan,
                        "alert_rate": float(np.mean(d.alert))})
    pd.DataFrame(res).to_csv(out / "p1_integrity.csv", index=False)
    (out / "p1_calibration.txt").write_text("\n".join(notes) + "\n")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(Sm[["scenario", "method", "h_rmse_mean", "h_rmse_std", "clk_rmse_ns_mean", "clk_rmse_ns_std"]]
              .to_string(index=False))
        print(pd.DataFrame(res).to_string(index=False))
    print("\n".join(notes[:2]))


if __name__ == "__main__":
    main()
