"""Data and output locations, overridable with environment variables.

  CORENAV_OBS      GNSS-SDR observables and per-run logs   (default ~/Datasets/TEXBAT_obs)
  CORENAV_FLOWS    trained residual flows                  (default <repo>/models/flows if present)
  CORENAV_RESULTS  aggregated CSV files and table rows     (default <repo>/results)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env(name, default):
    return Path(os.environ.get(name, default)).expanduser()


OBS = _env("CORENAV_OBS", "~/Datasets/TEXBAT_obs")
_bundled = ROOT / "models" / "flows"
FLOWS = _env("CORENAV_FLOWS", _bundled if _bundled.is_dir() else "~/Datasets/corenav_models/flows")
_paper = ROOT.parent / "Paper_CausalGNSS" / "results"
# In the authors' workspace (experiments/ next to the paper) results go to the
# paper's folder; in a clone of the repository, to <repo>/results.
_in_workspace = ROOT.name == "experiments" and _paper.parent.is_dir()
RESULTS = _env("CORENAV_RESULTS", _paper if _in_workspace else ROOT / "results")
