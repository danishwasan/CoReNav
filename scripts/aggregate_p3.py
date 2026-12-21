"""Aggregate the Protocol P3 runs (run_p1.py --attack ...) into Table VI.

  python scripts/aggregate_p3.py

Reads ~/Datasets/TEXBAT_obs/clean*/p1_clean*_p3_<profile>_r<rate>_s<seed>.parquet
and writes to ../Paper_CausalGNSS/results/:
  p3_errors.csv     per recording, profile, method, seed: horizontal p95 / RMSE /
                    max after the onset, detection delay and localisation
                    precision / recall (CoReNav's shift test; RAIM-FDE's exclusions)
  p3_summary.csv    mean over seeds (and recordings)
  tables/tab_res_adaptive_rows.tex
"""
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
import corenav.paths as _paths  # noqa: E402
OBS = _paths.OBS
PROFILES = ["position_push", "time_push", "meaconing", "subset", "inertia_drift", "defense_aware"]
METHODS = ["unprot", "gating", "raim_fde", "raim_ins", "ins_fb", "corenav"]
LABEL = {"unprot": "Unprot.", "gating": "Gating", "raim_fde": "RAIM-FDE", "raim_ins": "RAIM-INS",
         "ins_fb": "INS-FB", "corenav": r"\method"}


def main():
    out = _paths.RESULTS
    (out / "tables").mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(str(OBS / "clean*" / "p1_clean*_p3_*_s[0-9]*.parquet"))):
        m = re.search(r"p1_(clean\w+?)_p3_(\w+?)_r([\d.]+)_s(\d+)\.parquet", f)
        if not m:
            continue
        rec, prof, rate, seed = m.group(1), m.group(2), float(m.group(3)), int(m.group(4))
        df = pd.read_parquet(f)
        on = float(df.onset_ft.iloc[0])
        cn = df[df.method == "corenav"].sort_values("t")
        alarm = cn[(cn.nA > 0) & (cn.ft >= on)]
        false_alarm = bool(((cn.nA > 0) & (cn.ft < on) & (cn.ft >= 80.0)).any())
        delay = float(alarm.ft.iloc[0] - on) if len(alarm) else np.nan
        for meth, g in df.groupby("method"):
            if meth not in METHODS:
                continue
            a = g[g.ft >= on]
            h = np.hypot(a.en, a.ee)
            rows.append({"recording": rec, "profile": prof, "rate": rate, "seed": seed, "method": meth,
                         "h_p95": float(np.quantile(h, 0.95)), "h_rmse": float(np.sqrt(np.mean(h**2))),
                         "h_max": float(h.max()), "delay_s": delay if meth == "corenav" else np.nan,
                         "false_alarm_before_onset": false_alarm if meth == "corenav" else np.nan})
    if not rows:
        print("no P3 runs found")
        return
    E = pd.DataFrame(rows)
    E.to_csv(out / "p3_errors.csv", index=False)
    S = E.groupby(["profile", "method"]).agg(h_p95=("h_p95", "mean"), h_p95_sd=("h_p95", "std"),
                                             h_rmse=("h_rmse", "mean"), n=("seed", "count"),
                                             delay_s=("delay_s", "mean")).reset_index()
    S.to_csv(out / "p3_summary.csv", index=False)
    tex = []
    for meth in METHODS:
        q = S[S.method == meth].set_index("profile")
        cells = [("%.1f" % q.loc[p, "h_p95"]) if p in q.index else r"\tv" for p in PROFILES]
        tex.append(f"{LABEL[meth]:9s} & " + " & ".join(cells) + r" \\")
    (out / "tables" / "tab_res_adaptive_rows.tex").write_text("\n".join(tex) + "\n")
    with pd.option_context("display.width", 200):
        print(S.to_string(index=False))


if __name__ == "__main__":
    main()
