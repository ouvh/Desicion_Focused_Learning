#!/bin/bash
# SLURM job for the whole reproduction grid (run_all.py) on ONE node.
#
# Submit from the reproduction/ folder, with the conda env active:
#     conda activate spo
#     sbatch run_slurm.sh
# Follow it:
#     squeue -u $USER                   # job state
#     tail -f slurm-<jobid>.out         # one line per finished experiment
#     python run_all.py --status        # progress per group (from a login shell, any time)
#
# The grid is ~29 CPU-hours of single-threaded jobs; the longest single job is ~2.5 h, so with
# 40 CPUs it takes ~3 h. run_all.py is resumable: if the job hits its time limit, just submit
# it again and only the unfinished experiments run.
#
#SBATCH --job-name=spo-repro
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40        # = number of parallel experiments
#SBATCH --mem=48G                 # each experiment uses < 1 GB
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j.out
## Uncomment / adapt if your cluster requires them:
##SBATCH --partition=cpu
##SBATCH --account=<your_account>

set -eo pipefail   # (no -u: conda's activation scripts use unset variables)

# SLURM runs a copy of this script, so work from the submission folder, which must be reproduction/
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f run_all.py ]; then
    echo "ERROR: submit from the reproduction/ folder (cd reproduction && sbatch run_slurm.sh)" >&2
    exit 1
fi

# Python environment. sbatch exports the submitting shell's environment by default, so an activated
# conda env is inherited. Otherwise activate it here (set CONDA_BASE if conda is not on PATH):
if ! python -c "import gurobipy, torch, numba" 2>/dev/null; then
    CONDA_BASE="${CONDA_BASE:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")}"
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate spo
fi

# One thread per experiment: parallelism comes from running many experiments at once.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1

WORKERS="${SLURM_CPUS_PER_TASK:-8}"
echo "node: $(hostname)  cpus: $WORKERS  python: $(command -v python)  start: $(date)"
python -u run_all.py --workers "$WORKERS"
echo "done: $(date)"
python -u run_all.py --status
