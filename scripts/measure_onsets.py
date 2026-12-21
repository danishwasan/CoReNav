"""Measure the attack onset of each TEXBAT scenario against its clean recording.

  python scripts/measure_onsets.py ds2 [ds3 ...] [--K 8] [--baseline-s 20]

Each scenario replays the clean recording of the same day as its authentic
signal (ds1-4, 7, 8: cleanStatic; ds5, 6: cleanDynamic), so before the onset
its observables agree with the clean ones at the same GPS time up to receiver
noise. Per 10-Hz epoch (GNSS-SDR observables, common satellites only):

  cn0   mean over satellites of C/N0(scenario) - C/N0(clean)          (dB-Hz)
  cn0d  spread over satellites of that difference (std)              (dB-Hz)
        -- a spoofer at matched power raises C/N0 on some channels and
        lowers it on others (interference), which the mean can miss (ds5).
  cm    common-mode pseudorange difference (median over satellites)   (m)
        -- a time push moves every satellite together. GNSS-SDR's own
        receiver-time re-syncs (steps of tens of ms * c) are removed as
        steps > 1 km within one epoch; a spoofer's push is far slower.
  dif   max over satellites of |drho_s - db (1 - rhodot_s / c)|        (m)
        -- a position push moves satellites differently. The two receivers
        tag the same receiver time at true times that differ by db / c, so a
        clock difference db enters each satellite scaled by (1 - rhodot_s/c);
        after an 80-ms re-sync that is up to ~64 m per satellite. db is the
        median of drho_s / (1 - rhodot_s / c).
  dopc  common-mode range-rate (Doppler) difference (median)          (m/s)
  dopd  max over satellites of |drhodot_s - dopc|                     (m/s)
        -- carrier-based: a code/carrier-aligned spoofer disturbs the
        carrier loops before it moves pseudoranges or C/N0.

The per-satellite statistics (cn0d, dif, dopd) leave out each satellite's
first and last second of every arc common to both recordings: loss and
reacquisition of lock produce Doppler and pseudorange transients (ds5: dopd
spikes at 46-58 s as satellites are lost from the dynamic recording).
dif and dopd also leave out weak signals, C/N0 < WEAK_CN0 in the clean
recording (unaffected by the attack): under a fade, the tracking noise of
the two recordings is independent and reaches 20 m/s in Doppler (ds5,
PRN 3 at 53-56 s, C/N0 39 -> 32 dB-Hz).

Each statistic is smoothed by a 1-s running median. Its baseline is the
first `baseline_s` seconds of common epochs: median m and robust scale
s = max(1.4826 MAD, floor). The onset of a statistic is the first epoch from
which |stat - m| > K s holds continuously for `hold_s` seconds. The scenario
onset is the earliest over the statistics. Times are reported as GPS time and
as file time of the scenario recording (sample counter / fs).

This measures when the attack becomes visible in the observables. Where a
scenario file is bit-identical to its clean file before the attack (checked
with `cmp`), the first differing sample gives the exact time the spoofing
signal was added; both are recorded in configs/onsets.yaml.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import corenav.paths as _paths  # noqa: E402
from corenav.io.gnsssdr import read_observables              # noqa: E402
from corenav.io.rinex import C, LAMBDA_L1, SEC_PER_WEEK, read_nav  # noqa: E402

OBS = _paths.OBS
CLEAN = {"ds1": "cleanStatic", "ds2": "cleanStatic", "ds3": "cleanStatic", "ds4": "cleanStatic",
         "ds7": "cleanStatic", "ds8": "cleanStatic", "ds5": "cleanDynamic", "ds6": "cleanDynamic"}
WEAK_CN0 = 37.0                            # dB-Hz, clean recording
EDGE = 10                                  # 1 s in tk units (0.1 s)
FLOOR = {"cn0": 0.05, "cn0d": 0.05, "cm": 0.05, "dif": 0.05, "dopc": 0.005, "dopd": 0.005}


def load(name):
    run = OBS / name
    eph_df, _ = read_nav(glob.glob(str(run / "*.*N"))[0])
    obs = read_observables(run, int(eph_df.week.iloc[0]))
    obs["tk"] = np.round(obs.t * 10).astype(np.int64)        # 0.1-s epoch key
    return obs


PPRX = Path("~/Datasets/TEXBAT/processed").expanduser()


def load_pprx(name):
    """UT pprx observables (TEXBAT processed/<name>/channel.mat; columns per
    logFileDocumentation/channeldef.txt). File time = RRT."""
    import scipy.io as sio
    d = sio.loadmat(PPRX / name / "channel.mat")
    a = np.asarray(d[[k for k in d if not k.startswith("__")][0]]).T
    a = a[(a[:, 2] != 9999) & (a[:, 9] == 1)]
    df = pd.DataFrame({"t": a[:, 3] + a[:, 4], "rrt": a[:, 1], "prn": a[:, 13].astype(int),
                       "rho": a[:, 7], "rhodot": -a[:, 5] * LAMBDA_L1, "cn0": a[:, 8]})
    df.attrs["trk_time_offset_s"] = float(np.median(df.t - df.rrt))
    return df


def merge_interp(scn, cln, max_dt=0.3):
    """Clean observables interpolated per satellite to the scenario epochs."""
    out = []
    for prn, g in scn.groupby("prn"):
        c = cln[cln.prn == prn].sort_values("t")
        if len(c) < 2:
            continue
        i = np.clip(np.searchsorted(c.t.to_numpy(), g.t.to_numpy()), 1, len(c) - 1)
        t0, t1 = c.t.to_numpy()[i - 1], c.t.to_numpy()[i]
        ok = (t1 - t0 < max_dt) & (g.t.to_numpy() >= t0) & (g.t.to_numpy() <= t1)
        w = np.where(ok, (g.t.to_numpy() - t0) / np.maximum(t1 - t0, 1e-9), np.nan)
        h = g.copy()
        for col in ("rho", "cn0", "rhodot"):
            v = c[col].to_numpy()
            h[col + "_c"] = (1 - w) * v[i - 1] + w * v[i]
        h["tk"] = np.round(h.t * 10).astype(np.int64)
        out.append(h.rename(columns={"rho": "rho_s", "cn0": "cn0_s", "rhodot": "rhodot_s", "t": "t_s"}))
    m = pd.concat(out)
    # Reject interpolation across a clean-receiver clock step (> 1 km in one interval).
    return m[np.abs(m.rho_s - m.rho_c) < 1e8]


def statistics(scn, cln, interp=False):
    if interp:
        m = merge_interp(scn, cln)
    else:
        m = scn.merge(cln, on=["tk", "prn"], suffixes=("_s", "_c"))
    m = m[np.isfinite(m.rho_s) & np.isfinite(m.rho_c)]
    m["drho"] = m.rho_s - m.rho_c
    m["dcn0"] = m.cn0_s - m.cn0_c
    g = m.groupby("tk")
    st = pd.DataFrame({"t": g.t_s.first(), "nsat": g.size(),
                       "cn0": g.dcn0.mean(), "cm": g.drho.median()})
    # Arc edges (tk in 0.1-s units): rows within EDGE of an arc's start or end.
    m = m.sort_values(["prn", "tk"])
    new_arc = (m.prn != m.prn.shift()) | (m.tk.diff() > 1)
    arc = new_arc.cumsum()
    t0a = m.tk.groupby(arc).transform("min")
    t1a = m.tk.groupby(arc).transform("max")
    inner = (m.tk - t0a >= EDGE) & (t1a - m.tk >= EDGE)
    st["cn0d"] = m[inner].groupby("tk").dcn0.std()
    inner = inner & (m.cn0_c >= WEAK_CN0)
    st = st[st.nsat >= 4]
    # Remove receiver-time re-sync steps (> 1 km between consecutive epochs).
    d = np.diff(st.cm.to_numpy(), prepend=st.cm.iloc[0])
    steps = np.where(np.abs(d) > 1e3, d, 0.0)
    st["cm"] = st.cm - np.cumsum(steps)
    st["n_resync_removed"] = int((steps != 0).sum())
    scale = 1.0 - m.rhodot_s.fillna(0.0) / C
    db = (m.drho / scale).groupby(m.tk).transform("median")
    st["dif"] = (m.drho - db * scale).abs()[inner].groupby(m.tk[inner]).max()
    if "rhodot_c" in m:
        m["ddop"] = m.rhodot_s - m.rhodot_c
        dc = m.groupby("tk").ddop.median()
        st["dopc"] = dc
        st["dopd"] = (m.ddop - m.tk.map(dc)).abs()[inner].groupby(m.tk[inner]).max()
    return st


def onset(st, col, K, baseline_s, hold_s=2.0):
    t = st.t.to_numpy()
    x = st[col].rolling(10, center=True, min_periods=5).median().to_numpy()
    base = t < t[0] + baseline_s
    med = np.nanmedian(x[base])
    s = max(1.4826 * np.nanmedian(np.abs(x[base] - med)), FLOOR[col])
    out = np.abs(x - med) > K * s
    n_hold = int(round(hold_s * 10))
    for i in np.nonzero(out)[0]:
        if i + n_hold <= len(out) and out[i:i + n_hold].all():
            return t[i], med, s
    return None, med, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", nargs="+")
    ap.add_argument("--K", type=float, default=8.0)
    ap.add_argument("--baseline-s", type=float, default=20.0)
    ap.add_argument("--pprx", action="store_true", help="use UT pprx observables (ds2, ds3, ds7)")
    a = ap.parse_args()
    loader = load_pprx if a.pprx else load
    cache = {}
    for sc in a.scenarios:
        cl = CLEAN[sc]
        cache.setdefault(cl, loader(cl))
        scn = loader(sc)
        off = scn.attrs["trk_time_offset_s"]
        st = statistics(scn, cache[cl], interp=a.pprx)
        t0 = st.t.iloc[0]
        print(f"\n{sc} vs {cl}: {len(st)} common epochs, file time "
              f"{(t0 % SEC_PER_WEEK) - off:.1f}-{(st.t.iloc[-1] % SEC_PER_WEEK) - off:.1f} s, "
              f"{st.n_resync_removed.iloc[0]} re-sync steps removed")
        res = {}
        for col in [c for c in ("cn0", "cn0d", "cm", "dif", "dopc", "dopd") if c in st]:
            to, med, s = onset(st, col, a.K, a.baseline_s)
            res[col] = to
            ft = None if to is None else (to % SEC_PER_WEEK) - off
            print(f"  {col:4s} baseline {med:+.3f} +- {s:.3f}: onset "
                  + ("none" if to is None else f"GPS TOW {to % SEC_PER_WEEK:.1f}, file {ft:.1f} s"))
        hits = [v for v in res.values() if v is not None]
        if hits:
            tmin = min(hits)
            print(f"  ONSET {sc}: file {(tmin % SEC_PER_WEEK) - off:.1f} s "
                  f"(GPS TOW {tmin % SEC_PER_WEEK:.1f}), first statistic: "
                  f"{[k for k, v in res.items() if v == tmin][0]}")
        if not a.pprx:
            st.to_parquet(OBS / sc / f"onset_stats_vs_{cl}.parquet")


if __name__ == "__main__":
    main()
