#!/usr/bin/env bash
# Process one TEXBAT recording with GNSS-SDR.
#   run_gnsssdr.sh NAME [SECONDS] [TRK_DUMP]
#     NAME       cleanStatic | cleanDynamic | ds1..ds8 | cleanStatic80
#     SECONDS    process only the first SECONDS of the file (default: all)
#     TRK_DUMP   true|false, write per-channel tracking dumps (default: true;
#                they supply C/N0, ~160 MB per recording)
# Submit as a SLURM array:
#   sbatch --array=0-9 scripts/run_gnsssdr.sh      (SLURM_ARRAY_TASK_ID selects NAME)
#SBATCH -J gnsssdr
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -o logs/slurm_%x_%a.log
set -euo pipefail

ALL=(cleanStatic cleanDynamic ds1 ds2 ds3 ds4 ds5 ds6 ds7 ds8 cleanStatic80)
NAME="${1:-${ALL[${SLURM_ARRAY_TASK_ID:-0}]}}"
SECONDS_ARG="${2:-0}"
TRK_DUMP="${3:-true}"

# Repository root: the submit directory under SLURM (sbatch runs a spooled
# copy of this script), else the parent of scripts/.
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RAW="${TEXBAT_RAW:-$HOME/Datasets/TEXBAT}"
TAG="${NAME}"; [ "$SECONDS_ARG" != 0 ] && TAG="${NAME}_first${SECONDS_ARG}s"
OUT="${CORENAV_OBS:-$HOME/Datasets/TEXBAT_obs}/$TAG"
# SignalSource.samples counts int16 items (I and Q separately) for
# item_type=ishort (25 MS/s complex = 5e7 items per second).
SAMPLES=$(( SECONDS_ARG * 25000000 * 2 ))

mkdir -p "$OUT/trk"
sed -e "s#@INPUT@#$RAW/$NAME.bin#" -e "s#@OUT@#$OUT#g" \
    -e "s#@SAMPLES@#$SAMPLES#" -e "s#@TRK_DUMP@#$TRK_DUMP#" \
    "$HERE/configs/gnsssdr/texbat.conf.in" > "$OUT/run.conf"

# Use the GNSS-SDR env directly: `conda` is not on PATH inside SLURM jobs.
GNSSSDR_ENV="${GNSSSDR_ENV:-$HOME/.conda/envs/gnsssdr}"
export PATH="$GNSSSDR_ENV/bin:$PATH"
command -v gnss-sdr >/dev/null || { echo "gnss-sdr not found in $GNSSSDR_ENV"; exit 127; }

cd "$OUT"   # GNSS-SDR writes some files to the working directory
echo "[$(date '+%F %T')] $NAME -> $OUT (samples=$SAMPLES)"
gnss-sdr --version || true
start=$(date +%s)
gnss-sdr --config_file="$OUT/run.conf" --log_dir="$OUT" > "$OUT/gnss-sdr.stdout" 2> "$OUT/gnss-sdr.stderr" || {
  rc=$?; echo "gnss-sdr exited with $rc"; tail -n 30 "$OUT/gnss-sdr.stderr"; exit 1; }
echo "[$(date '+%F %T')] done in $(( $(date +%s) - start )) s"
tail -n 5 "$OUT/gnss-sdr.stdout"
