#!/usr/bin/env bash
# Run every line of a job list ("NAME ARGS..." -> scripts/run_p1.py ARGS).
#
#   bash experiments/run_jobs.sh experiments/04_P1_texbat/jobs.txt            # locally, one after another
#   bash experiments/run_jobs.sh experiments/04_P1_texbat/jobs.txt --slurm    # one SLURM job per line
#
# Environment: CORENAV_PYTHON (interpreter, default "python"); SBATCH_ARGS
# (extra sbatch options, e.g. "-p mypartition"); MAX_QUEUED (SLURM jobs
# allowed in the queue at once, default 6). Each run writes
# $CORENAV_OBS/<recording>/p1_<recording><tag>_s<seed>.parquet.
set -euo pipefail
LIST="$1"; MODE="${2:-local}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs
PY="${CORENAV_PYTHON:-python}"
while read -r name args; do
  [ -z "${name:-}" ] && continue
  case "$name" in \#*) continue ;; esac
  if [ "$MODE" = "--slurm" ]; then
    while [ "$(squeue -u "$USER" -h -t R,PD | wc -l)" -ge "${MAX_QUEUED:-6}" ]; do sleep 30; done
    # shellcheck disable=SC2086
    sbatch --parsable --mem=8G -J "$name" ${SBATCH_ARGS:-} scripts/slurm_py.sh scripts/run_p1.py $args
  else
    echo "[$(date '+%F %T')] $name"
    # shellcheck disable=SC2086
    PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" scripts/run_p1.py $args > "logs/$name.log" 2>&1
  fi
done < "$LIST"
