#!/bin/bash
#SBATCH --partition=portal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --chdir=/share/portal/kk837/task_curriculum_nov25
#SBATCH --output=/share/portal/kk837/task_curriculum_nov25/outputs/v18_redteam/slurm_%x_%j.out
# Videos of v18 on ONE design and ONE sheet, one clip per material bucket (the buckets the C / W / TAU edges make:
# two neighbouring bins along one axis = the two sides of a boundary). Pinned start, heading 90 deg, fold in place,
# sampled actions, shared render look. Clips: <OUT>/*.mp4, named by bucket and outcome.
#   SHAPE=<design> SHEET="[[L,W,slab]]" C="[lo,mid,hi]" W="[lo,hi]" TAU="[lo,hi]" OUT=<dir> [LABEL=..] sbatch -J render_<what> render_cells.sbatch [overrides]
set -uo pipefail
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/rl_games" RC_PLATE_BOX=1
export TMPDIR=/tmp/${USER}_rc_${SLURM_JOB_ID}; mkdir -p "$TMPDIR"
CK=${CK:-outputs/material_finetune/2026-11-29_v18_2flaps/0_v18_2flaps/nn/snap_0_v18_2flaps_ep_4200.pth}
PIN="env.reset.reset_position_noise_x=0.0 env.reset.reset_position_noise_y=0.0 env.reset.reset_position_noise_z=0.0 env.reset.reset_dof_pos_random_interval_arm=0.0 env.reset.reset_dof_pos_random_interval_fingers=0.0 env.reset.reset_dof_vel_random_interval=0.0 env.reset.table_reset_z_range=0.0"
/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python experiments/nov27_controlled_evals/render_rigid_cloth.py \
  --headless --enable_cameras --checkpoint "$CK" --cycle_buckets --seed ${SEED:-1} --keep_randomization --max_steps 6000 \
  --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --label "${LABEL:-v18}" --out "$OUT" \
  "env.fold_pool.shapes=[$SHAPE]" "env.fold_pool.geometry_list=$SHEET" env.fold_pool.num_geometries=1 \
  "env.fold_pool.goal_task.fold_c_edges=$C" "env.fold_pool.goal_task.fold_w_edges=$W" "env.fold_pool.goal_task.fold_tau_edges=$TAU" \
  "env.fold_pool.goal_task.fold_yaw_edges_deg=[-90.5,-89.5]" env.fold_pool.goal_task.random_fold_only=true \
  env.fold_pool.goal_task.hold_limit_table=null env.fold_pool.goal_task.sgs_group_by_geometry=false env.fold_pool.init_fold_prob=0.0 \
  env.reward.distance_delta_rew_scale=0.0 env.termination.ordered_tolerance=0.02 $PIN "$@"
echo "sim rc=$?"
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 .venv/isaaclab3/bin/python experiments/nov27_controlled_evals/render_recording.py "$OUT"
echo "render rc=$?"; ls "$OUT"; rm -rf "$TMPDIR"
