#!/bin/bash
#SBATCH --job-name=train_material_finetune
#SBATCH --partition=portal
#SBATCH --exclude=portal-compute-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=7-00:00:00
#SBATCH --requeue
#SBATCH --chdir=/share/portal/kk837/task_curriculum_nov25
#SBATCH --output=/share/portal/kk837/task_curriculum_nov25/outputs/material_finetune/slurm_%x_%j.out
# Finetune of the clean point-cloud Play policy on hinged rigid plates covering every fabric material
# (isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml + dr/materials.yaml).
#   sbatch experiments/nov27_material_finetune/train.sbatch                 # the run
#   SMOKE=1 sbatch -J smoke_material_finetune experiments/nov27_material_finetune/train.sbatch   # 5 epochs, 192 envs
set -uo pipefail
mkdir -p outputs/material_finetune
export RC_PLATE_BOX=1 RUN_TAG=${RUN_TAG:-material_finetune}
BASE=${BASE:-pretrained_policy/finetune_base/play_pc_real_clean_ft5_last_20261127_1801.pth}
experiments/train.sh --task Isaacsimenvs-RigidCloth-Direct-v0 \
  --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml \
  --checkpoint "$BASE" "$@"
