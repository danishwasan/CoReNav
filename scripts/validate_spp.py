"""Validate the m^iota models: our SPP vs GNSS-SDR's RTKLIB solution.

Usage: python scripts/validate_spp.py ~/Datasets/TEXBAT_obs/<run_dir>
Prints per-epoch statistics of the position difference (ENU, m), the
pseudorange residual RMS, the clock drift, and the carrier-minus-code
consistency (should be constant per arc up to 2x ionosphere and noise).
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corenav.io.rinex import read_nav, read_obs           # noqa: E402
from corenav.models.gps import Ephemerides                 # noqa: E402
from corenav.nav import earth                              # noqa: E402
from corenav.nav.spp import solve_epoch                    # noqa: E402


def read_nmea_gga(path):
    rows = []
    for line in open(path):
        f = line.strip().split(",")
        if not f[0].endswith("GGA") or not f[2]:
            continue
        lat = (int(f[2][:2]) + float(f[2][2:]) / 60) * (1 if f[3] == "N" else -1)
        lon = (int(f[4][:3]) + float(f[4][3:]) / 60) * (1 if f[5] == "E" else -1)
        h = float(f[9]) + (float(f[11]) if f[11] else 0.0)    # MSL + geoid sep = ellipsoidal
        rows.append((f[1], lat, lon, h))
    return pd.DataFrame(rows, columns=["utc", "lat", "lon", "h"])


def main(run_dir):
    run_dir = Path(run_dir).expanduser()
    obs = read_obs(glob.glob(str(run_dir / "*.*O"))[0])
    eph_df, iono = read_nav(glob.glob(str(run_dir / "*.*N"))[0])
    eph = Ephemerides(eph_df)
    print(f"obs: {obs.t.nunique()} epochs, PRNs {sorted(obs.prn.unique())}")
    print(f"nav: {len(eph_df)} ephemerides, PRNs {eph.prns}; Klobuchar decoded: {iono['alpha'] is not None}")

    sols, x0 = [], None
    for t, g in obs.groupby("t"):
        s = solve_epoch(eph, t, g, iono, x0=x0)
        if s is None:
            continue
        x0 = np.append(s["p"], s["b"])
        sols.append((t, *s["p"], s["b"], *s["v"], s["d"], np.sqrt(np.mean(s["res"] ** 2)),
                     len(s["prns"])))
    sol = pd.DataFrame(sols, columns=["t", "x", "y", "z", "b", "vx", "vy", "vz", "d",
                                      "res_rms", "nsat"])
    print(f"SPP: {len(sol)} epochs solved, {sol.nsat.min()}-{sol.nsat.max()} satellites")

    p_mean = sol[["x", "y", "z"]].mean().to_numpy()
    lat, lon, h = earth.ecef_to_geodetic(p_mean)
    R = earth.C_n_e(lat, lon)
    ned = (sol[["x", "y", "z"]].to_numpy() - p_mean) @ R
    print(f"mean position: lat {np.rad2deg(lat):.7f}, lon {np.rad2deg(lon):.7f}, h {h:.2f} m")
    print(f"scatter (std) N/E/D: {ned.std(0).round(2)} m; "
          f"pseudorange residual RMS median {sol.res_rms.median():.2f} m")
    vel_ned = sol[["vx", "vy", "vz"]].to_numpy() @ R
    print(f"velocity mean N/E/D {vel_ned.mean(0).round(3)} m/s, std {vel_ned.std(0).round(3)}; "
          f"clock drift {sol.d.mean():.2f} m/s")

    gga = read_nmea_gga(run_dir / "nmea_pvt.nmea")
    if len(gga):
        # GNSS-SDR writes ellipsoidal height in the altitude field (geoid sep. 0).
        # Match epochs: NMEA time is UTC; GPS - UTC = 16 s in 2012.
        day0 = np.floor(sol.t.iloc[0] / 86400.0) * 86400.0
        hh, mm, ss = (gga.utc.str[:2].astype(int), gga.utc.str[2:4].astype(int),
                      gga.utc.str[4:].astype(float))
        t_g = day0 + hh * 3600 + mm * 60 + ss + 16.0
        r = earth.geodetic_to_ecef(np.deg2rad(gga.lat), np.deg2rad(gga.lon), gga.h)
        diffs = []
        for tg, rg in zip(t_g, r):
            k = np.argmin(np.abs(sol.t.to_numpy() - tg))
            if abs(sol.t.iloc[k] - tg) < 0.05:
                diffs.append((rg - sol[["x", "y", "z"]].iloc[k].to_numpy()) @ R)
        if diffs:
            diffs = np.array(diffs)
            print(f"GNSS-SDR minus ours, {len(diffs)} matched epochs (N/E/D): "
                  f"mean {diffs.mean(0).round(2)} m, RMS {np.sqrt((diffs**2).mean(0)).round(2)} m")

    # Carrier-minus-code: constant per continuous arc up to 2I + noise.
    cmc = obs.assign(cmc=obs.phi - obs.rho).groupby("prn").cmc
    drift = (cmc.last() - cmc.first()).abs()
    print("carrier-minus-code change over the file per PRN (m):",
          drift.round(2).to_dict())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "~/Datasets/TEXBAT_obs/cleanStatic_first120s")
