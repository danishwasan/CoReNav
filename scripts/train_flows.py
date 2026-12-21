"""Train the residual flows g^iota_theta on attack-free data and check calibration.

  python scripts/train_flows.py [recording] [--L N] [--tag NAME]

Steps:
  1. residuals r = y - m(x_ref) at the reference position (cached as parquet);
  2. split by file time: train+val = [start, train_end), test = [train_end, end);
     the carrier phase is time-differenced (TDCP) inside each split;
  3. per observable type, fit the flow (early stopping on the last part of the
     training window) and two references on the same data:
       gauss_el : zero-mean Gaussian, sigma = a * sqrt(1 + 1/sin^2 el)  (the EKF's R)
       flow_L0  : the flow without lagged residuals (ablation "w/o temporal context")
  4. on the held-out clean test window: NLL per sample, KS statistic of the PIT
     u -> Phi(u), and the empirical coverage of the central 95% and 99.9% intervals.

The test window is clean signal, but it is the authentic part of the attack
scenarios that replay this recording, so it is used here only for this
calibration report, never for training or model selection.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import corenav.paths as _paths  # noqa: E402
from corenav.io.gnsssdr import read_observables              # noqa: E402
from corenav.io.rinex import read_nav                         # noqa: E402
from corenav.models import flows, residuals                   # noqa: E402
from corenav.models.gps import Ephemerides                    # noqa: E402

OBS_ROOT = _paths.OBS
OUT_ROOT = _paths.FLOWS
COL = {"rho": "r_rho", "rhodot": "r_rhodot", "tdcp": "r_tdcp", "cn0": "r_cn0"}


def load_residuals(name, rec, rcfg):
    cache = OBS_ROOT / name / "residuals_raw.parquet"
    run = OBS_ROOT / name
    eph_df, iono = read_nav(glob.glob(str(run / "*.*N"))[0])
    if cache.exists():
        df = pd.read_parquet(cache)
        if "r_lock" not in df:              # caches from before the lock indicator
            obs = read_observables(run, int(eph_df.week.iloc[0]))
            df = df.merge(obs[["t", "prn", "lock"]].rename(columns={"lock": "r_lock"}),
                          on=["t", "prn"], how="left")
            df.to_parquet(cache)
        return df
    obs = read_observables(run, int(eph_df.week.iloc[0]))
    if "ref_traj" in rec:                   # dynamic: make_reference_traj.py output
        tr = pd.read_parquet(run / rec["ref_traj"])
        tt = tr.t.to_numpy()
        P, V = tr[["x", "y", "z"]].to_numpy(), tr[["vx", "vy", "vz"]].to_numpy()
        ref_pos = lambda t: np.array([np.interp(t, tt, P[:, i]) for i in range(3)])  # noqa: E731
        ref_vel = lambda t: np.array([np.interp(t, tt, V[:, i]) for i in range(3)])  # noqa: E731
        obs = obs[(obs.t >= tt[0]) & (obs.t <= tt[-1])]
    else:
        ref_pos, ref_vel = rec["ref_ecef_m"], None
    df = residuals.raw_residuals(obs, Ephemerides(eph_df), iono, ref_pos, ref_vel,
                                 el_mask_deg=rcfg["el_mask_deg"], env=rec["env"])
    if "ref_traj" in rec:
        # The reference velocity at an epoch next to a Doppler-fallback step
        # (make_reference_traj.py) contains the Doppler being modelled: no r_rhodot there.
        dop = tt[(tr.src == "doppler").to_numpy()]
        near = np.isin(df.t.to_numpy(), np.concatenate([dop, tt[np.searchsorted(tt, dop) - 1]]))
        df.loc[near, "r_rhodot"] = np.nan
    df.to_parquet(cache)
    return df


def _tensors(df, col, L, m, s, cn0=False):
    x = torch.tensor(df[col].to_numpy(), dtype=torch.float32)
    c = torch.tensor(flows.context(df, col, L, m, s, cn0))
    return x, c


def fit_flow(tr, va, col, L, cfg, cn0=False):
    a, t = cfg["architecture"], cfg["training"]
    torch.manual_seed(t["seed"])
    m, s = float(tr[col].mean()), float(tr[col].std())
    f = flows.ConditionalFlow1D(flows.ctx_dim(L, cn0), a["n_splines"], a["bins"], a["hidden"],
                                a["tail_bound"], m, s)
    xt, ct = _tensors(tr, col, L, m, s, cn0)
    xv, cv = _tensors(va, col, L, m, s, cn0)
    opt = torch.optim.Adam(f.parameters(), lr=t["lr"])
    best, best_state, bad = np.inf, None, 0
    for it in range(t["max_iters"]):
        i = torch.randint(0, len(xt), (min(t["batch"], len(xt)),))
        loss = -f.log_prob(xt[i], ct[i]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (it + 1) % t["eval_every"] == 0:
            with torch.no_grad():
                v = -f.log_prob(xv, cv).mean().item()
            if v < best - 1e-4:
                best, bad = v, 0
                best_state = {k: p.clone() for k, p in f.state_dict().items()}
            else:
                bad += 1
                if bad >= t["patience"]:
                    break
    f.load_state_dict(best_state)
    return f, {"val_nll": best, "iters": it + 1, "r_mean": m, "r_std": s, "cn0_ctx": cn0}


def fit_gauss_el(tr, col):
    """ML fit of a in sigma^2 = a^2 (1 + 1/sin^2 el), zero mean."""
    se = np.maximum(np.sin(tr.el.to_numpy()), 0.1)
    k = 1 + 1 / se**2
    return float(np.sqrt(np.mean(tr[col].to_numpy() ** 2 / k)))


def calib(u, nll):
    """Calibration of standard-normal noise u: KS of the PIT and interval coverage."""
    au = np.abs(u)
    return {"n": int(len(u)), "nll": float(np.mean(nll)),
            "ks": float(stats.kstest(stats.norm.cdf(u), "uniform").statistic),
            "cov95": float(np.mean(au <= stats.norm.ppf(0.975))),
            "cov999": float(np.mean(au <= stats.norm.ppf(0.9995))),
            "u_mean": float(np.mean(u)), "u_std": float(np.std(u)),
            "u_lag1_corr": None}


def eval_flow(f, df, col, L, info):
    x, c = _tensors(df, col, L, info["r_mean"], info["r_std"], info.get("cn0_ctx", False))
    with torch.no_grad():
        u, ld = f.to_noise(x, c)
        nll = -(-0.5 * (u**2 + np.log(2 * np.pi)) + ld)
    return u.numpy(), nll.numpy()


def eval_gauss(a, df, col):
    se = np.maximum(np.sin(df.el.to_numpy()), 0.1)
    sig = a * np.sqrt(1 + 1 / se**2)
    u = df[col].to_numpy() / sig
    return u, 0.5 * (u**2 + np.log(2 * np.pi)) + np.log(sig)


def lag1_corr(df, u):
    """Correlation of consecutive u of the same satellite arc (whiteness check)."""
    d = df.assign(u=u).sort_values(["arc", "t"])
    same = (d.arc.to_numpy()[1:] == d.arc.to_numpy()[:-1]) & (np.diff(d.t.to_numpy()) < 0.15)
    uu = d.u.to_numpy()
    return float(np.corrcoef(uu[1:][same], uu[:-1][same])[0, 1]) if same.sum() > 10 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", nargs="?", default="cleanStatic")
    ap.add_argument("--L", type=int, default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/flows.yaml"))
    rec = cfg["recordings"][args.recording]
    L = cfg["architecture"]["L"] if args.L is None else args.L
    tag = args.tag or f"{args.recording}_L{L}"
    out = OUT_ROOT / tag
    out.mkdir(parents=True, exist_ok=True)

    raw = load_residuals(args.recording, rec, cfg["residuals"])
    t0, t_end = raw.t_file.min(), raw.t_file.max() + 1e-3
    t_tr = rec["train_end_file_s"]
    t_va = t_tr - cfg["training"]["val_fraction"] * (t_tr - t0)
    dyn = "ref_traj" in rec
    cmin = cfg["residuals"].get("tdcp_cn0_min_dbhz")
    lmin = cfg["residuals"].get("carrier_lock_min")
    parts = {k: residuals.split(raw, a_, b_, project_los=dyn, cn0_min=cmin, lock_min=lmin)
             for k, (a_, b_) in {"train": (t0, t_va), "val": (t_va, t_tr), "test": (t_tr, t_end)}.items()}
    print(f"{args.recording}: t_file {t0:.1f}-{t_end:.1f} s; train {t0:.1f}-{t_va:.1f}, "
          f"val {t_va:.1f}-{t_tr:.1f}, test {t_tr:.1f}-{t_end:.1f}")

    report = {"recording": args.recording, "L": L, "split_s": [t0, t_va, t_tr, t_end],
              "config": cfg["architecture"], "types": {}}
    for typ, col in COL.items():
        P = {k: residuals.add_lags(v[np.isfinite(v[col])], col, L) for k, v in parts.items()}
        rep = {"n_train": len(P["train"]), "n_val": len(P["val"]), "n_test": len(P["test"]),
               "n_sats_train": int(P["train"].prn.nunique())}
        cn0 = typ == "tdcp" and cfg["architecture"].get("tdcp_cn0_context", False)
        f, info = fit_flow(P["train"], P["val"], col, L, cfg, cn0)
        torch.save({"state": f.state_dict(), "info": info, "L": L, "cn0_ctx": cn0,
                    "arch": cfg["architecture"]}, out / f"{typ}.pt")
        u, nll = eval_flow(f, P["test"], col, L, info)
        rep[f"flow_L{L}"] = {**calib(u, nll), "u_lag1_corr": lag1_corr(P["test"], u),
                             "val_nll": info["val_nll"], "iters": info["iters"]}
        if L:
            P0 = {k: residuals.add_lags(v[np.isfinite(v[col])], col, 0) for k, v in parts.items()}
            f0, info0 = fit_flow(P0["train"], P0["val"], col, 0, cfg, cn0)
            u0, nll0 = eval_flow(f0, P0["test"], col, 0, info0)
            rep["flow_L0"] = {**calib(u0, nll0), "u_lag1_corr": lag1_corr(P0["test"], u0)}
        if typ != "cn0":
            a = fit_gauss_el(P["train"], col)
            ug, nllg = eval_gauss(a, P["test"], col)
            rep["gauss_el"] = {**calib(ug, nllg), "u_lag1_corr": lag1_corr(P["test"], ug),
                               "sigma_a": a}
        rep["test_resid_std"] = float(P["test"][col].std())
        rep["train_resid_std"] = float(P["train"][col].std())
        report["types"][typ] = rep
        print(f"\n[{typ}] train {rep['n_train']}  test {rep['n_test']}  "
              f"std train/test {rep['train_resid_std']:.3g}/{rep['test_resid_std']:.3g}")
        for k in dict.fromkeys((f"flow_L{L}", "flow_L0", "gauss_el")):
            if k in rep:
                r = rep[k]
                print(f"  {k:9s} NLL {r['nll']:8.3f}  KS {r['ks']:.3f}  cov95 {r['cov95']:.3f}  "
                      f"cov99.9 {r['cov999']:.4f}  u std {r['u_std']:.2f}  lag1 {r['u_lag1_corr']}")
    json.dump(report, open(out / "report.json", "w"), indent=1)
    print(f"\nmodels and report.json in {out}")


if __name__ == "__main__":
    main()
