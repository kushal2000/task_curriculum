#!/bin/bash
#SBATCH --partition=portal
#SBATCH --exclude=portal-compute-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --chdir=/share/portal/kk837/task_curriculum_nov25
#SBATCH --output=/share/portal/kk837/task_curriculum_nov25/outputs/finetune_with_dr/slurm_%x_%j.out
# Smoke of reward.all_fingertips_contact_window_s on v18b (v18_2flaps ep4200) in material_finetune's world: 12 of the
# 108 buckets x 4 geometries x 3 episodes, with the fingertip-contact shares printed every 400 steps.
#   WINDOW=0.0 sbatch -J <name> ...   (condition off: which fingertips v18b uses)      WINDOW=1.0: the condition on
set -uo pipefail
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games RC_PLATE_BOX=1
export TMPDIR=/tmp/${USER}_smoke_${SLURM_JOB_ID}; mkdir -p $TMPDIR
/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python experiments/nov29_bucket_eval/bucket_eval.py --headless \
  --checkpoint outputs/material_finetune/2026-11-29_v18_2flaps/0_v18_2flaps/nn/snap_0_v18_2flaps_ep_4200.pth \
  --shard 0 --num_shards 9 --geoms 4 --eps 3 --num_envs 256 --out outputs/finetune_with_dr/${SLURM_JOB_NAME} \
  env.reward.all_fingertips_contact_window_s=${WINDOW:-0.0} "$@"
echo "rc=$?"; rm -rf $TMPDIR
