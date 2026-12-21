"""Per-epoch latency of CoReNav's online phase (Section VI-D of the paper).

  python scripts/latency_summary.py [--from-file-s S]

Reads the runs tagged _lat_np<N> (run_p1.py --n-p N --tag _lat_np<N>) and
reports, per run, the mean, median, 99th percentile and the share of epochs
above the 100 ms epoch interval, over all evaluated epochs, over epochs
without an alarm, and over recovery epochs (an alarm is active, nA > 0).
The paper reports all epochs of each run (default); --from-file-s restricts
the statistics to file times >= S.
lat_ms covers the trusted filter, the mechanism-shift test, recovery and
certification; baselines and attack injection are not timed.
"""
import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import corenav.paths as _paths  # noqa: E402


def stats(x):
    x = np.asarray(x, float)
    if not len(x):
        return {"n": 0}
    return {"n": len(x), "mean_ms": x.mean(), "median_ms": np.median(x),
            "p99_ms": np.quantile(x, 0.99), "frac_gt_100ms": float(np.mean(x > 100.0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-file-s", type=float, default=None)
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(str(_paths.OBS / "*" / "p1_*_lat_np*_s*.parquet"))):
        d = pd.read_parquet(f)
        d = d[d.method == "corenav"]
        if a.from_file_s is not None:
            d = d[d.ft >= a.from_file_s]
        n_p = int(re.search(r"_lat_np(\d+)", f).group(1))
        for subset, g in (("all", d), ("no_alarm", d[d.nA == 0]), ("recovery", d[d.nA > 0])):
            rows.append({"run": Path(f).name, "N_p": n_p, "subset": subset, **stats(g.lat_ms)})
    if not rows:
        print("no _lat_np runs found under", _paths.OBS)
        return
    T = pd.DataFrame(rows)
    out = _paths.RESULTS
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / "latency.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(T.to_string(index=False))


if __name__ == "__main__":
    main()
