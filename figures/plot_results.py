"""Result figures for the CoReNav paper, generated from experiment outputs.

Generates (from CSV files in --data, default: results/)
  figures/res_timeseries.pdf  Fig. 3  horizontal error vs time on TEXBAT ds6
  figures/res_stanford.pdf    Fig. 4  error vs protection level (all epochs)
  figures/res_drift.pdf       (optional, only if results/drift.csv exists)

Input files and columns
  timeseries_ds6.csv  t_s, method, h_err_m, pl_m
                      t_s is time relative to the attack onset (negative before
                      onset); pl_m is required for CoReNav and may be empty for
                      the other methods.
  drift.csv           profile, method, drift_mps, p95_err_m
                      profile is "position_push" or "inertia_drift".
  integrity.csv       err_m, pl_m        (one row per epoch, CoReNav only)

Usage
  python figures/plot_results.py --al 10.0
  python figures/plot_results.py --demo --out /tmp/preview   # pipeline test

--demo fabricates SYNTHETIC numbers only to test the plotting pipeline. Demo
figures are stamped "SYNTHETIC" and are never written into figures/.
"""
import argparse
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIX Two Text", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#52514e",
    "xtick.color": "#52514e",
    "ytick.color": "#52514e",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "grid.color": "#e4e3df",
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)          # repository root
FIGDIR = os.path.join(PAPER, "figures")

# Fixed method -> style mapping, identical in every figure. Colors follow the
# validated categorical order (adjacent CVD dE >= 9.1, normal-vision >= 19.6);
# each method also has its own marker, so identity never relies on color alone.
# CoReNav is drawn in ink as the emphasized series.
STYLE = {
    "Unprot.":  dict(color="#2a78d6", marker="o"),
    "Gating":   dict(color="#eb6834", marker="s"),
    "RAIM-FDE": dict(color="#1baf7a", marker="^"),
    "RAIM-INS": dict(color="#eda100", marker="v"),
    "INS-FB":   dict(color="#e87ba4", marker="D"),
    "LSE":      dict(color="#008300", marker="P"),
    "IRM":      dict(color="#6250d6", marker="X"),
    "CoReNav":  dict(color="#0b0b0b", marker="*"),
}
ORDER = list(STYLE)
INK2 = "#52514e"
AL_COLOR = "#8a8984"


def style_of(m):
    s = dict(STYLE.get(m, dict(color="#7a7a7a", marker="o")))
    s["lw"] = 1.5 if m == "CoReNav" else 1.0
    s["zorder"] = 5 if m == "CoReNav" else 3
    return s


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fnum(x):
    return float(x) if x not in (None, "", "nan") else np.nan


def stamp(ax, demo):
    if demo:
        ax.text(0.5, 0.5, "SYNTHETIC", transform=ax.transAxes, fontsize=22,
                color="#c0392b", alpha=0.25, ha="center", va="center", rotation=20,
                zorder=10)


def finish(ax):
    ax.grid(True, which="major")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# ---------------------------------------------------------------------------
def fig_timeseries(rows, al, out, demo=False):
    series = defaultdict(lambda: ([], [], []))
    for r in rows:
        t, e, p = series[r["method"]]
        t.append(fnum(r["t_s"]))
        e.append(fnum(r["h_err_m"]))
        p.append(fnum(r.get("pl_m")))
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    if "CoReNav" in series:
        t, _, p = map(np.asarray, series["CoReNav"])
        ax.plot(t, p, color="#8a8984", lw=1.0, zorder=4,
                label=r"$\mathrm{PL}_k$ of CoReNav")
    for m in [m for m in ORDER if m in series]:
        t, e, _ = map(np.asarray, series[m])
        s = style_of(m)
        ax.plot(t, e, color=s["color"], lw=s["lw"], zorder=s["zorder"], label=m,
                marker=s["marker"], markevery=max(1, len(t) // 8), ms=4.5,
                markeredgecolor="white", markeredgewidth=0.5)
    ax.axvline(0, color=INK2, lw=0.8, ls=(0, (4, 2)), zorder=2)
    ax.text(0, 1.02, " onset", transform=ax.get_xaxis_transform(), fontsize=6.8,
            color=INK2, va="bottom")
    ax.axhline(al, color=AL_COLOR, lw=0.8, ls=(0, (1, 1.5)), zorder=2)
    ax.text(1.0, al, "AL ", transform=ax.get_yaxis_transform(), fontsize=6.8,
            color=INK2, ha="right", va="bottom")
    ax.set_yscale("log")
    errs = np.concatenate([np.asarray(v[1]) for v in series.values()])
    errs = errs[np.isfinite(errs) & (errs > 0)]
    if errs.size:
        ax.set_ylim(bottom=10 ** np.floor(np.log10(np.percentile(errs, 1) * 0.8)))
    ax.set_xlabel("Time relative to attack onset (s)")
    ax.set_ylabel("Horizontal error (m)")
    finish(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False,
              ncol=3, handlelength=1.8, columnspacing=1.0)
    stamp(ax, demo)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_drift(rows, out, demo=False):
    data = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for r in rows:
        x, y = data[r["profile"]][r["method"]]
        x.append(fnum(r["drift_mps"]))
        y.append(fnum(r["p95_err_m"]))
    panels = [("position_push", "(a) Consistent position push"),
              ("inertia_drift", "(b) Inertia-aware slow drift")]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.35), sharey=True)
    handles = {}
    for ax, (key, title) in zip(axes, panels):
        for m in [m for m in ORDER if m in data[key]]:
            x, y = map(np.asarray, data[key][m])
            idx = np.argsort(x)
            s = style_of(m)
            (h,) = ax.plot(x[idx], y[idx], color=s["color"], lw=s["lw"],
                           zorder=s["zorder"], marker=s["marker"], ms=4.5,
                           markeredgecolor="white", markeredgewidth=0.5)
            handles[m] = h
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_title(title, pad=3)
        ax.set_xlabel("Drift rate (m/s)")
        finish(ax)
        stamp(ax, demo)
    axes[0].set_ylabel("95th-pct. horizontal error (m)")
    ms = [m for m in ORDER if m in handles]
    fig.legend([handles[m] for m in ms], ms, loc="lower center", ncol=4,
               frameon=False, bbox_to_anchor=(0.5, -0.02), handlelength=1.8,
               columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.16, 1, 1), w_pad=0.6)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_stanford(rows, al, out, demo=False):
    err = np.array([fnum(r["err_m"]) for r in rows])
    pl = np.array([fnum(r["pl_m"]) for r in rows])
    ok = np.isfinite(err) & np.isfinite(pl)
    err, pl = err[ok], pl[ok]
    hi = max(np.nanpercentile(np.r_[err, pl], 99.9) * 1.15, al * 2.2)
    bins = np.linspace(0, hi, 120)
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    H, xe, ye = np.histogram2d(err, pl, bins=[bins, bins])
    H = np.ma.masked_where(H.T == 0, H.T)
    mesh = ax.pcolormesh(xe, ye, H, cmap="Blues", norm=LogNorm(vmin=1, vmax=H.max()),
                         shading="flat", rasterized=True, zorder=2)
    cb = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label("Epochs", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    ax.plot([0, hi], [0, hi], color=INK2, lw=0.8, zorder=3)
    ax.axhline(al, color=INK2, lw=0.8, ls=(0, (4, 2)), zorder=3)
    ax.axvline(al, color=INK2, lw=0.8, ls=(0, (4, 2)), zorder=3)
    lab = dict(fontsize=6.8, color=INK2, ha="center", va="center", zorder=4)
    ax.text(al * 0.42, al * 0.80, "Nominal", **lab)
    ax.text(al * 0.80, al * 0.25, "MI", **lab)
    ax.text((al + hi) / 2, al * 0.45, "HMI", **lab)
    ax.text(al * 0.45, (al + hi) / 2, "Unavailable", **lab)
    n = len(err)
    mi = int(np.sum((err > pl) & (pl <= al) & (err <= al)))
    hmi = int(np.sum((err > al) & (pl <= al)))
    avail = 100.0 * np.mean(pl <= al) if n else float("nan")
    ax.set_title(f"{n:,} epochs   MI: {mi}   HMI: {hmi}   Availability: {avail:.1f}%",
                 fontsize=6.8, color=INK2, pad=3)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("Position error (m)")
    ax.set_ylabel(r"Protection level $\mathrm{PL}_k$ (m)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    stamp(ax, demo)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------------------
def write_demo(d):
    """SYNTHETIC numbers for testing the pipeline only. Not results."""
    rng = np.random.default_rng(0)
    os.makedirs(d, exist_ok=True)
    t = np.arange(-60, 241, 2.0)
    with open(os.path.join(d, "timeseries_ds6.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "method", "h_err_m", "pl_m"])
        for m, g in (("Unprot.", 1.5), ("INS-FB", 0.25), ("LSE", 0.12), ("CoReNav", 0.0)):
            for ti in t:
                base = 1.0 + 0.3 * rng.standard_normal() ** 2
                e = base + (g * max(ti, 0) ** (1.2 if m == "Unprot." else 1.0))
                pl = (2.5 + 0.01 * max(ti, 0)) if m == "CoReNav" else ""
                w.writerow([ti, m, abs(e), pl])
    with open(os.path.join(d, "drift.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["profile", "method", "drift_mps", "p95_err_m"])
        for prof in ("position_push", "inertia_drift"):
            for i, m in enumerate(ORDER):
                for r in (0.1, 0.3, 1, 3, 10):
                    w.writerow([prof, m, r, (1 + i) * (0.5 + r) * (0.3 if m == "CoReNav" else 1)])
    with open(os.path.join(d, "integrity.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["err_m", "pl_m"])
        for _ in range(20000):
            pl = abs(rng.gamma(4, 0.5))
            w.writerow([abs(rng.normal(0, pl / 4)), pl])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(PAPER, "results"))
    ap.add_argument("--out", default=FIGDIR)
    ap.add_argument("--al", type=float, default=10.0, help="alert limit in meters")
    ap.add_argument("--demo", action="store_true",
                    help="plot SYNTHETIC data to test the pipeline (never into figures/)")
    a = ap.parse_args()
    if a.demo:
        if os.path.abspath(a.out) == os.path.abspath(FIGDIR):
            raise SystemExit("--demo output must not go into figures/; pass --out DIR")
        a.data = os.path.join(a.out, "demo_data")
        write_demo(a.data)
    os.makedirs(a.out, exist_ok=True)
    jobs = [
        ("timeseries_ds6.csv", "res_timeseries.pdf",
         lambda r, o: fig_timeseries(r, a.al, o, a.demo)),
        ("drift.csv", "res_drift.pdf", lambda r, o: fig_drift(r, o, a.demo)),
        ("integrity.csv", "res_stanford.pdf",
         lambda r, o: fig_stanford(r, a.al, o, a.demo)),
    ]
    for src, dst, fn in jobs:
        p = os.path.join(a.data, src)
        if not os.path.exists(p):
            print(f"skip {dst}: {p} not found")
            continue
        out = os.path.join(a.out, dst)
        fn(read_csv(p), out)
        if a.demo:
            plt.rcParams["savefig.dpi"] = 220
            fn(read_csv(p), out.replace(".pdf", ".png"))
        print("wrote", out)


if __name__ == "__main__":
    main()
