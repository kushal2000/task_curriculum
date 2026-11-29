#!/bin/bash
#SBATCH --job-name=render_rigid_policy
#SBATCH --partition=portal
#SBATCH --exclude=portal-compute-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=01:30:00
#SBATCH --chdir=/share/portal/kk837/task_curriculum_nov25
#SBATCH --output=/share/portal/kk837/task_curriculum_nov25/outputs/renders/slurm_%x_%j.out
# MP4s of a policy on the finetune's own rigid-plate episodes (material_finetune.yaml, randomization ON: starts,
# materials, goal_random fold / move problems), one design: 4 episodes of env 0, the goal as green dots.
#   CKPT=<.pth> DESIGN=<box2-top-both|strips4-top-both|...> TAG=<name> sbatch experiments/nov27_controlled_evals/render_rigid_policy.sbatch
set -uo pipefail
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/rl_games" RC_PLATE_BOX=1
export TMPDIR=/tmp/${USER}_${SLURM_JOB_ID}; mkdir -p "$TMPDIR"
OUT=outputs/renders/finetune_${TAG}_${DESIGN}
/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python experiments/nov27_controlled_evals/render_rigid_cloth.py \
  --headless --enable_cameras --checkpoint "$CKPT" --episodes ${EPISODES:-4} --seed ${SEED:-1} --keep_randomization \
  --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --label "$TAG" --out "$OUT" \
  "env.fold_pool.shapes=[$DESIGN]" "$@"
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 .venv/isaaclab3/bin/python experiments/nov27_controlled_evals/render_recording.py "$OUT"
