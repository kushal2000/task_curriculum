#!/bin/bash
#SBATCH --partition=portal
#SBATCH --exclude=portal-compute-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --chdir=/share/portal/kk837/task_curriculum_nov25
#SBATCH --output=/share/portal/kk837/task_curriculum_nov25/outputs/finetune_with_dr/slurm_%x_%j.out
# The fingertip-contact flag against geometry, and the gate against what the reward paid
# (experiments/dec01_finetune_with_dr/check_fingertip_touch.py), with the Play policy on box2_10cm_pinned.
set -uo pipefail
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games RC_PLATE_BOX=1
export TMPDIR=/tmp/${USER}_check_${SLURM_JOB_ID}; mkdir -p $TMPDIR
/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python experiments/dec01_finetune_with_dr/check_fingertip_touch.py --headless \
  --checkpoint ${CKPT:-pretrained_policy/finetune_base/play_pc_real_rl_from_dagger_tol75_c_last_20261130_2228.pth} \
  env.fold_pool.goal_task.hold_limit_table=null "$@"
echo "rc=$?"; rm -rf $TMPDIR
