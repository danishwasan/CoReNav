"""Minimal readers for the RINEX 3.0x files written by GNSS-SDR (GPS only).

The files are fixed-format (RINEX 3.02, IGS/RTCM), so these readers parse
them directly instead of using georinex, which is much slower on 10-Hz data.

Time is represented as GPS seconds since the GPS epoch (1980-01-06 00:00:00),
`t = week * 604800 + tow`, in float64 (resolution ~0.1 us around 2012, which
is ample for 10-Hz observables).
"""
from datetime import datetime

import numpy as np
import pandas as pd

GPS_EPOCH = datetime(1980, 1, 6)
SEC_PER_WEEK = 604800.0
C = 299792458.0                     # speed of light (m/s), IS-GPS-200
F_L1 = 1575.42e6
LAMBDA_L1 = C / F_L1


def gps_seconds(y, mo, d, h, mi, s):
    """GPS calendar date/time -> seconds since the GPS epoch."""
    return (datetime(y, mo, d, h, mi) - GPS_EPOCH).total_seconds() + s


def _f(s):
    s = s.strip().replace("D", "E").replace("d", "E")
    return float(s) if s else np.nan


# --------------------------------------------------------------- observation
def read_obs(path):
    """Read a RINEX 3 observation file.

    Returns a long DataFrame with one row per (epoch, satellite):
      t        GPS seconds of the receiver epoch
      prn      satellite number
      rho      pseudorange C1C (m)
      phi      carrier phase L1C converted to meters (cycles * lambda_L1)
      rhodot   range rate from Doppler, -D1C * lambda_L1 (m/s)
      cn0      S1C (dB-Hz)
      lli      loss-of-lock indicator of L1C (0 if blank)
      flag     epoch flag (0 = OK)
    """
    types = {}
    rows = []
    with open(path) as fh:
        for line in fh:
            label = line[60:].strip()
            if label == "SYS / # / OBS TYPES":
                sys_ = line[0]
                n = int(line[3:6])
                types[sys_] = line[7:60].split()[:n]
            elif label == "END OF HEADER":
                break
        if "G" not in types:
            raise ValueError(f"{path}: no GPS observation types")
        obs_types = types["G"]
        t = flag = None
        for line in fh:
            if line.startswith(">"):
                y, mo, d, h, mi = (int(line[2:6]), int(line[7:9]), int(line[10:12]),
                                   int(line[13:15]), int(line[16:18]))
                s = float(line[18:29])
                flag = int(line[31])
                t = gps_seconds(y, mo, d, h, mi, s)
                continue
            if not line.startswith("G") or t is None:
                continue
            prn = int(line[1:3])
            vals, llis = {}, {}
            for i, name in enumerate(obs_types):
                field = line[3 + 16 * i: 3 + 16 * (i + 1)]
                vals[name] = _f(field[:14]) if field[:14].strip() else np.nan
                llis[name] = int(field[14]) if len(field) > 14 and field[14].strip() else 0
            rows.append((t, prn, vals.get("C1C", np.nan), vals.get("L1C", np.nan),
                         vals.get("D1C", np.nan), vals.get("S1C", np.nan),
                         llis.get("L1C", 0), flag))
    df = pd.DataFrame(rows, columns=["t", "prn", "rho", "L1C", "D1C", "cn0", "lli", "flag"])
    df["phi"] = df["L1C"] * LAMBDA_L1
    df["rhodot"] = -df["D1C"] * LAMBDA_L1
    return df.drop(columns=["L1C", "D1C"])


# ---------------------------------------------------------------- navigation
EPH_FIELDS = [
    "af0", "af1", "af2",
    "iode", "crs", "delta_n", "m0",
    "cuc", "e", "cus", "sqrt_a",
    "toe", "cic", "omega0", "cis",
    "i0", "crc", "omega", "omega_dot",
    "idot", "l2_codes", "week", "l2p_flag",
    "sv_accuracy", "health", "tgd", "iodc",
    "t_transmit", "fit_interval",
]


def read_nav(path):
    """Read a RINEX 3 GPS navigation file.

    Returns (eph, iono): eph is a DataFrame with one row per broadcast
    ephemeris (columns `prn`, `toc` in GPS seconds, and EPH_FIELDS; `toe`
    is the time of week and `week` the GPS week of toe); iono is a dict with
    the Klobuchar coefficients 'alpha' and 'beta' (None if not decoded, i.e.
    all zero in the header).
    """
    alpha = beta = None
    recs = []
    with open(path) as fh:
        for line in fh:
            label = line[60:].strip()
            if label == "IONOSPHERIC CORR":
                vals = [_f(line[5 + 12 * i: 5 + 12 * (i + 1)]) for i in range(4)]
                if line.startswith("GPSA"):
                    alpha = vals
                elif line.startswith("GPSB"):
                    beta = vals
            elif label == "END OF HEADER":
                break
        lines = fh.readlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.startswith("G"):
            i += 1
            continue
        prn = int(line[1:3])
        y, mo, d, h, mi, s = (int(line[4:8]), int(line[9:11]), int(line[12:14]),
                              int(line[15:17]), int(line[18:20]), int(line[21:23]))
        vals = [_f(line[23 + 19 * k: 23 + 19 * (k + 1)]) for k in range(3)]
        for j in range(1, 8):
            body = lines[i + j].rstrip("\n")
            n_fields = 2 if j == 7 else 4
            vals += [_f(body[4 + 19 * k: 4 + 19 * (k + 1)]) for k in range(n_fields)]
        rec = dict(zip(EPH_FIELDS, vals))
        rec["prn"] = prn
        rec["toc"] = gps_seconds(y, mo, d, h, mi, s)
        recs.append(rec)
        i += 8
    eph = pd.DataFrame(recs)
    if len(eph):
        eph = eph.drop_duplicates(subset=["prn", "toc", "iode"]).reset_index(drop=True)
    decoded = alpha is not None and beta is not None and any(alpha + beta)
    iono = {"alpha": alpha, "beta": beta} if decoded else {"alpha": None, "beta": None}
    return eph, iono
