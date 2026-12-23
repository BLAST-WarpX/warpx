#!/bin/bash
#SBATCH --job-name=warpx
#SBATCH --partition=T1H
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Small MPI smoke test; adjust resources for production simulations.
# Submit with sbatch --account=<your_account> sunrise.sbatch <executable> <inputs> [overrides].
set -eo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: sbatch --account=<your_account> sunrise.sbatch <executable> <inputs> [overrides]" >&2
    exit 1
fi

source "$HOME/sunrise_warpx.profile"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1

srun --kill-on-bad-exit=1 -n "$SLURM_NTASKS" "$@"
