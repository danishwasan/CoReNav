"""Readers for GNSS-SDR's internal dumps (MATLAB v7.3 / HDF5 files).

The observables dump is the primary source of observables: GNSS-SDR's RINEX
writer skipped epochs on TEXBAT (117 of ~200 epochs at 10 Hz in the
2026-12-08 test), whereas the dump has every 20-ms epoch. Pseudorange and
Doppler are identical to RINEX (< 0.5 mm); the carrier phase differs from
RINEX by a constant per arc, which the ambiguity absorbs.

C/N0 is not in the observables dump; it comes from the per-channel tracking
dumps. Their TOW_ms field is not filled by GNSS-SDR 0.0.21 (all zeros), so
tracking samples are timed by the sample counter: RX_time = count/fs + offset,
with the offset constant per run. It is estimated by matching tracking C/N0
values exactly to the RINEX S1C values, which GNSS-SDR copies from tracking.

Output format matches corenav.io.rinex.read_obs: columns t, prn, rho, phi,
rhodot, cn0, lli, flag.
"""
import glob
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .rinex import LAMBDA_L1, SEC_PER_WEEK, read_obs


def _load(path):
    with h5py.File(path, "r") as f:
        return {k: f[k][:] for k in f.keys()}


def internal_fs(run_dir):
    text = (Path(run_dir) / "run.conf").read_text()
    return float(re.search(r"^GNSS-SDR\.internal_fs_sps=(\S+)", text, re.M).group(1))


def _tracking_samples(trk_dir):
    frames = []
    for path in sorted(Path(trk_dir).glob("trk_ch_*.mat")):
        d = _load(path)
        frames.append(pd.DataFrame({
            "count": d["PRN_start_sample_count"].ravel().astype(np.int64),
            "prn": d["PRN"].ravel().astype(int),
            "cn0": d["CN0_SNV_dB_Hz"].ravel(),
            "lock": d["carrier_lock_test"].ravel()}))
    df = pd.concat(frames) if frames else pd.DataFrame(columns=["count", "prn", "cn0", "lock"])
    return df[(df.prn > 0) & (df.cn0 > 0)].sort_values(["prn", "count"])


def estimate_tracking_offset(run_dir, trk, fs, max_spread_s=0.03):
    """Offset (s) with RX_time = count/fs + offset, from exact C/N0 matches with RINEX."""
    obs_files = glob.glob(str(Path(run_dir) / "*.*O"))
    if not obs_files:
        raise FileNotFoundError(f"{run_dir}: no RINEX obs file to time the tracking dumps")
    r = read_obs(obs_files[0])
    offsets = []
    for prn, g in trk.groupby("prn"):
        c = np.round(g.cn0.to_numpy(), 3)
        cnt = g["count"].to_numpy()
        for t, v in zip(*r.loc[r.prn == prn, ["t", "cn0"]].to_numpy().T):
            hit = np.nonzero(np.abs(c - v) < 5e-4)[0]
            if len(hit) == 1:
                offsets.append(t % SEC_PER_WEEK - cnt[hit[0]] / fs)
    if len(offsets) < 10:
        raise RuntimeError(f"{run_dir}: only {len(offsets)} C/N0 matches to time the tracking dumps")
    offsets = np.array(offsets)
    med = np.median(offsets)
    spread = np.percentile(np.abs(offsets - med), 90)
    if spread > max_spread_s:
        raise RuntimeError(f"{run_dir}: tracking time offset not consistent (90% spread {spread:.3f} s)")
    return med


def read_observables(run_dir, week, rate_hz=10.0, cn0_window_s=0.1):
    """Observables at `rate_hz` from <run_dir>/observables.mat (+ trk/ for C/N0).

    week: GPS week of the recording (e.g. from the broadcast ephemeris).
    lli is 1 at the first kept epoch of every continuous arc of a channel
    (a possible cycle slip), 0 otherwise. cn0 is the mean tracking C/N0 over
    the `cn0_window_s` ending at the epoch (NaN without tracking dumps). lock
    is the minimum of the PLL lock indicator (GNSS-SDR carrier_lock_test,
    cos 2*phase error of the prompt correlator, ~0.9 in lock) over the same
    window, i.e. over the interval of the epoch's time-differenced carrier
    phase; NaN without tracking dumps.
    """
    run_dir = Path(run_dir)
    d = _load(run_dir / "observables.mat")
    rx = d["RX_time"]                       # (N, n_ch) receiver time of week (s)
    valid = d["Flag_valid_pseudorange"].astype(bool)
    prn = d["PRN"].astype(int)
    n_ep, n_ch = rx.shape

    prev_valid = np.vstack([np.zeros((1, n_ch), bool), valid[:-1]])
    prev_prn = np.vstack([np.zeros((1, n_ch), int), prn[:-1]])
    arc_start = valid & (~prev_valid | (prn != prev_prn))
    step_ms = int(round(1000.0 / rate_hz))
    rx_ms = np.round(rx * 1000.0).astype(np.int64)
    keep = valid & (rx_ms % step_ms == 0)
    slip = np.zeros_like(valid)
    pending = np.zeros(n_ch, bool)
    for k in range(n_ep):                   # carry arc starts to the next kept epoch
        pending |= arc_start[k]
        slip[k] = keep[k] & pending
        pending &= ~keep[k]

    ii, cc = np.nonzero(keep)
    df = pd.DataFrame({
        "t": week * SEC_PER_WEEK + rx[ii, cc],
        "prn": prn[ii, cc],
        "rho": d["Pseudorange_m"][ii, cc],
        "phi": d["Carrier_phase_cycles"][ii, cc] * LAMBDA_L1,
        "rhodot": -d["Carrier_Doppler_hz"][ii, cc] * LAMBDA_L1,
        "cn0": np.nan,
        "lock": np.nan,
        "lli": slip[ii, cc].astype(int),
        "flag": 0,
    })

    trk_dir = run_dir / "trk"
    trk = _tracking_samples(trk_dir) if trk_dir.is_dir() else None
    if trk is not None and len(trk):
        fs = internal_fs(run_dir)
        offset = estimate_tracking_offset(run_dir, trk, fs)
        tow_rx = df.t.to_numpy() % SEC_PER_WEEK
        cn0 = np.full(len(df), np.nan)
        lock = np.full(len(df), np.nan)
        for p, g in trk.groupby("prn"):
            sel = (df.prn == p).to_numpy()
            if not sel.any():
                continue
            tt = g["count"].to_numpy() / fs + offset
            cs = np.concatenate([[0.0], np.cumsum(g.cn0.to_numpy())])
            hi = np.searchsorted(tt, tow_rx[sel], side="right")
            lo = np.searchsorted(tt, tow_rx[sel] - cn0_window_s, side="right")
            n = hi - lo
            with np.errstate(invalid="ignore", divide="ignore"):
                cn0[sel] = np.where(n > 0, (cs[hi] - cs[lo]) / np.maximum(n, 1), np.nan)
            lk = g.lock.to_numpy()
            ok = (n > 0) & (lo < len(lk))
            mins = np.full(n.shape, np.nan)
            if ok.any():
                # minimum over [lo, hi) per epoch; windows may overlap, so per-window reduce
                mins[ok] = [lk[a:b].min() for a, b in zip(lo[ok], hi[ok])]
            lock[sel] = mins
        df["cn0"] = cn0
        df["lock"] = lock
        df.attrs["trk_time_offset_s"] = offset
    return df.sort_values(["t", "prn"]).reset_index(drop=True)
