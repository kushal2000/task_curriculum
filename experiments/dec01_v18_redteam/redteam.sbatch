#!/bin/bash
#SBATCH --partition=portal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --chdir=/share/portal/kk837/task_curriculum_nov25
#SBATCH --output=/share/portal/kk837/task_curriculum_nov25/outputs/v18_redteam/slurm_%x_%j.out
# One red-team grid of v18 (v18_2flaps ep4200) in one startup (redteam_eval.py): SHAPES x SHEETS x material buckets,
# fold in place, pinned heading 90 deg (goal_random's -90), v18's own success criterion (ordered_sym, 20 mm, held 10).
#   SHAPES=a,b SHEETS="[[L,W,slab],...]" [C=..] [W=..] [TAU=..] [EPS=10] [REPS=1] sbatch -J redteam_<what> redteam.sbatch [overrides]
set -uo pipefail
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games RC_PLATE_BOX=1
export TMPDIR=/tmp/${USER}_redteam_${SLURM_JOB_ID}; mkdir -p $TMPDIR
CK=${CK:-outputs/material_finetune/2026-11-29_v18_2flaps/0_v18_2flaps/nn/snap_0_v18_2flaps_ep_4200.pth}
# The pinned start of the controlled evals (default): the sheet at the table centre, the robot at its default pose,
# the table at its nominal height. PINNED=0: the training starts (anywhere on the table, robot and table noise).
PIN="env.reset.reset_position_noise_x=0.0 env.reset.reset_position_noise_y=0.0 env.reset.reset_position_noise_z=0.0 env.reset.reset_dof_pos_random_interval_arm=0.0 env.reset.reset_dof_pos_random_interval_fingers=0.0 env.reset.reset_dof_vel_random_interval=0.0 env.reset.table_reset_z_range=0.0"
[ "${PINNED:-1}" = 0 ] && PIN=""
SHEETS=${SHEETS:-"[[0.10,0.10,0.001],[0.10,0.10,0.003],[0.10,0.10,0.005],[0.15,0.15,0.001],[0.15,0.15,0.003],[0.15,0.15,0.005],[0.25,0.15,0.001],[0.25,0.15,0.003],[0.25,0.15,0.005],[0.25,0.25,0.001],[0.25,0.25,0.003],[0.25,0.25,0.005]]"}
/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python experiments/dec01_v18_redteam/redteam_eval.py --headless \
  --checkpoint "$CK" --eps ${EPS:-10} --reps ${REPS:-1} --tag "${SLURM_JOB_NAME}" --out outputs/v18_redteam/${SLURM_JOB_NAME}.json \
  "env.fold_pool.shapes=[$SHAPES]" "env.fold_pool.geometry_list=$SHEETS" env.fold_pool.num_geometries=1 \
  "env.fold_pool.goal_task.fold_c_edges=${C:-[0.008,0.012,0.018,0.027,0.04]}" \
  "env.fold_pool.goal_task.fold_w_edges=${W:-[0.06,0.17,0.5]}" \
  "env.fold_pool.goal_task.fold_tau_edges=${TAU:-[0.001,0.003,0.03,0.2,0.6]}" \
  "env.fold_pool.goal_task.fold_yaw_edges_deg=[-90.5,-89.5]" env.fold_pool.goal_task.random_fold_only=true \
  env.fold_pool.goal_task.hold_limit_table=null env.fold_pool.goal_task.sgs_group_by_geometry=false env.fold_pool.init_fold_prob=0.0 \
  env.reward.distance_delta_rew_scale=0.0 env.termination.ordered_tolerance=0.02 $PIN "$@"
echo "rc=$?"; rm -rf $TMPDIR
