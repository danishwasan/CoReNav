#!/usr/bin/env bash
# Step 2: train the conditional normalizing-flow residual mechanisms on the
# attack-free part of each clean recording (cleanStatic up to 80 s,
# cleanDynamic up to 97 s; configs/flows.yaml). L = 5 is the full model,
# L = 0 the "w/o context" ablation; the TDCP flow always uses L = 0.
# The trained models used in the paper are already in models/flows/: set
# CORENAV_FLOWS to another folder to retrain without overwriting them.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
for rec in cleanStatic cleanDynamic; do
  python scripts/train_flows.py "$rec"          # -> $CORENAV_FLOWS/<rec>_L5
  python scripts/train_flows.py "$rec" --L 0    # -> $CORENAV_FLOWS/<rec>_L0
done
