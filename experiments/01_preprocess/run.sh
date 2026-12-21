#!/usr/bin/env bash
# Step 1: TEXBAT download, GNSS-SDR processing, attack onsets, dynamic reference.
# Run from the repository root. Needs about 430 GB for the raw recordings.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
RAW="${TEXBAT_RAW:-$HOME/Datasets/TEXBAT}"

# 1a. Download TEXBAT (resumable; re-run to continue, md5-checked).
bash data/fetch_texbat.sh "$RAW" 12

# 1b. GNSS-SDR at 10 Hz -> $CORENAV_OBS/<recording>/ (observables, tracking dumps, RINEX).
#     SLURM array over the 11 recordings, or call the script per recording.
if command -v sbatch >/dev/null; then
  mkdir -p logs; sbatch --array=0-9 --export=ALL,TEXBAT_RAW="$RAW" scripts/run_gnsssdr.sh
  echo "submitted; wait for the array to finish before 1c"; exit 0
else
  for r in cleanStatic cleanDynamic ds1 ds2 ds3 ds4 ds5 ds6 ds7 ds8; do
    TEXBAT_RAW="$RAW" bash scripts/run_gnsssdr.sh "$r"
  done
fi

# 1c. Attack onsets against the clean recordings (result already in configs/onsets.yaml).
python scripts/measure_onsets.py ds1 ds2 ds3 ds4 ds5 ds6 ds7 ds8

# 1d. Reference trajectory of the dynamic clean recording (TEXBAT has no ground truth).
python scripts/make_reference_traj.py cleanDynamic
