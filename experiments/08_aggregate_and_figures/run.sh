#!/usr/bin/env bash
# Step 8: aggregate the per-run logs into results/ and draw Figs. 3 and 4.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
python scripts/aggregate_p1.py --p-ir 1e-3 --p-fa 1e-3 --al 5 10 20   # Table II, Fig. 3 input
python scripts/aggregate_p3.py                                         # Table III
python scripts/aggregate_integrity.py --p-ir 1e-3 --p-fa 1e-3 --al 5 10 20   # Tables IV, V; Fig. 4 input
python scripts/latency_summary.py                                      # latency (Section VI-D)
python figures/plot_results.py --al 10                                 # figures/res_*.pdf
