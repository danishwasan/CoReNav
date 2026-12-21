#!/usr/bin/env bash
# Step 3: attack-free statistics of the mechanism-shift test (alarms disabled),
# from which the thresholds of Section V-C were chosen: tau0 = 10, tau = 50,
# kappa0 = 1.5, W = 50, tau_J = 35 (static) / 70 (dynamic), CUSUM clipping
# alpha_c = 1e-3 on the dynamic recording only. These values are the defaults
# of scripts/run_p1.py, so this step is needed only to re-derive them.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
python scripts/run_shift_real.py cleanStatic  --model flow --h0
python scripts/run_shift_real.py cleanDynamic --model flow --h0 --clip-alpha 1e-3
