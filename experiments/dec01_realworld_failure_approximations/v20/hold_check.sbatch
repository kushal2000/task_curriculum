#!/bin/bash
#SBATCH --partition=portal
#SBATCH --exclude=portal-compute-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --chdir=/share/portal/kk837/task_curriculum_nov25
# Fold-hold check of ONE curated locked set (own mode), 7 bending lengths in one startup:
#   SET=curated_s3_tpiece_500_locked sbatch -J hold_check_<set> outputs/v20/hold_check.sbatch
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games RC_PLATE_BOX=1
export TMPDIR=/tmp/${USER}_hold_${SET}_${SLURM_JOB_ID}; mkdir -p $TMPDIR
A=outputs/audits/fold_hold_curated
/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.tasks.cloth.tests.fold_hold_check --headless \
  --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --c 0.008 0.011 0.014 0.019 0.024 0.031 0.04 \
  --out "$A/${SET}_{design}_c{c}.csv" "env.fold_pool.variant_groups=[$SET]" env.fold_pool.num_geometries=500 \
  env.fold_pool.goal_task.hold_limit_table=null
echo "rc=$? $(ls $A/${SET}_*_c*.csv 2>/dev/null | wc -l) csvs"
rm -rf $TMPDIR
