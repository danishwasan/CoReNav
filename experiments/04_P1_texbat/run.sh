#!/usr/bin/env bash
# Usage: bash experiments/04_P1_texbat/run.sh [--slurm]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/../run_jobs.sh" "$HERE/jobs.txt" "${1:-local}"
