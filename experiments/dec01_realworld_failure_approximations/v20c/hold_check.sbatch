#!/bin/bash
#SBATCH --partition=portal
#SBATCH --exclude=portal-compute-01,portal-compute-02
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --chdir=/share/portal/kk837/task_curriculum_nov25
# v20c: fold-hold check of the expressive sheet (usheet4, soft seams) on the 1000 training sheets, own + simple modes,
# 7 bending lengths, 6144 envs (the training scale: also the first full-scale run of 32-plate sheets).
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games RC_PLATE_BOX=1
export TMPDIR=/tmp/${USER}_hold_usheet_${SLURM_JOB_ID}; mkdir -p $TMPDIR
A=outputs/audits/fold_hold_usheet
/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.tasks.cloth.tests.fold_hold_check --headless \
  --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --c 0.008 0.011 0.014 0.019 0.024 0.031 0.04 --rounds_designs 0 1 \
  --out "$A/usheet4_{design}_c{c}.csv" "env.fold_pool.shapes=[usheet4-top-both]" env.fold_pool.num_geometries=1000 env.scene.num_envs=6144 \
  "env.fold_pool.goal_task.design_buckets=[own,simple]" env.fold_pool.goal_task.hold_limit_table=null \
  env.physx_chain.slat_max_depenetration_velocity=0.3 env.rigid_cloth.soft_seam_stiffness=2000.0 env.rigid_cloth.soft_seam_damping=45.0 "$@"
echo "rc=$? $(ls $A/usheet4_*_c*.csv 2>/dev/null | wc -l) csvs"
rm -rf $TMPDIR
