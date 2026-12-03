#!/bin/bash
#SBATCH --job-name=fig1_blender
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=outputs/figures/fig1_teaser/slurm_blender_%j.out
# Fig. 1 stills in Blender Cycles (GPU), from the repo root:
#   BPY_PYTHON=<venv>/bin/python sbatch figures/fig1_teaser/render_blender.sbatch <spec.json>
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
BPY_PYTHON=${BPY_PYTHON:-/orcd/scratch/orcd/011/hglin/venv_bpy/bin/python}
echo "[fig1] node $(hostname -s) spec $1"
"$BPY_PYTHON" figures/fig1_teaser/render_blender.py "$1" 2>&1 | grep -E --line-buffered "^\[fig1\]|Error|Traceback|^\s+File"
