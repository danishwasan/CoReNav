#!/usr/bin/env bash
# Run one Python entry point of this repository on a SLURM compute node,
# single-threaded (the experiments were run this way; unpinned BLAS/torch
# thread pools oversubscribe a node when many runs share it).
#   sbatch -J NAME [-p PARTITION] [--mem=8G] scripts/slurm_py.sh scripts/run_p1.py ds4 --seed 0
# Set CORENAV_PYTHON to the interpreter of the corenav environment if it is
# not the first "python" on PATH. Logs go to logs/slurm_<name>_<jobid>.log.
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -o logs/slurm_%x_%j.log
set -euo pipefail
N="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N NUMEXPR_NUM_THREADS=$N
export PYTHONNOUSERSITE=1
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
exec "${CORENAV_PYTHON:-python}" "$@"
