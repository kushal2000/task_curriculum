#!/bin/bash
# The SLURM side of `run.py --submit`: the same command, on the node. Partition, excludes etc.: PHYS_SBATCH_ARGS in site.env.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --requeue
#SBATCH --output=slurm_logs/%x_%j.out
cd "$SLURM_SUBMIT_DIR" || exit 1
echo "[phys] $(hostname -s) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1): $*"
exec python3 physics_tests/run.py "$@"
