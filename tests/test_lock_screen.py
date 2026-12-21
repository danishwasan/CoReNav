"""PLL lock-indicator screen of TDCP and Doppler residuals (training side)."""
import numpy as np
import pandas as pd

from corenav.models import residuals


def _df():
    t = np.round(np.arange(6) * 0.1, 3)
    rows = []
    for prn, off in ((1, 0.0), (2, 0.3), (3, -0.2)):
        for k, tk in enumerate(t):
            rows.append(dict(t=tk, t_file=tk, prn=prn, arc=prn * 10000, el=0.8, az=0.0,
                             phi_raw=off + 0.001 * k, r_rhodot=0.01, r_cn0=45.0,
                             r_lock=0.3 if (prn == 2 and k == 3) else 0.9))
    return pd.DataFrame(rows)


def test_low_lock_removes_that_tdcp_and_doppler_only():
    out = residuals.split(_df(), 0.0, 1.0, lock_min=0.85)
    bad = (out.prn == 2) & np.isclose(out.t, 0.3)
    assert out.loc[bad, "r_tdcp"].isna().all() and out.loc[bad, "r_rhodot"].isna().all()
    good = ~bad & (out.t > 0.05)
    assert out.loc[good, "r_tdcp"].notna().all() and out.loc[good, "r_rhodot"].notna().all()


def test_unknown_lock_passes():
    df = _df().assign(r_lock=np.nan)
    out = residuals.split(df, 0.0, 1.0, lock_min=0.85)
    assert out.loc[out.t > 0.05, "r_tdcp"].notna().all()
