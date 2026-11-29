#!/bin/bash
#SBATCH --job-name=throughput_recipe
#SBATCH --partition=portal
#SBATCH --exclude=portal-compute-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --chdir=/share/portal/kk837/task_curriculum_nov25
#SBATCH --output=/share/portal/kk837/task_curriculum_nov25/outputs/throughput/slurm_%x_%j.out
# Env throughput of a recipe at its full env count (isaacsimenvs/scripts/evaluation/recipe_throughput.py).
#   sbatch -J throughput_<name> --export=ALL,RECIPE=<recipe.yaml>,TAG=<name> experiments/nov27_material_finetune/throughput.sbatch [hydra overrides]
set -uo pipefail
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/rl_games"
export RC_PLATE_BOX=${RC_PLATE_BOX:-1} TMPDIR=/tmp/${USER}_${SLURM_JOB_ID}; mkdir -p "$TMPDIR"
/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.scripts.evaluation.recipe_throughput --headless \
  --experiment "$RECIPE" --out outputs/throughput/${TAG}.json "$@"
