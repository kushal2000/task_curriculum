#!/bin/bash
# Never launched. Needs the travel sector without goal tasks, which only the git branch yiboc/2026-12-22_snapshot_before_cleanup has.
# The folds away from the thumb (README, round 10): goal180_angle seed 2 (dec21_angle_progress, keypoint policy, split d0 / d1), which turns the
# plates with the index, middle and little finger, continued from its epoch 6000 on goals within SECTOR / 2 of 50 deg only (the opposite of round 5's 230 deg).
#   experiments/dec21_progress_goal/finger_side.sh        [SECTOR=180] [EPOCHS=9000] [TIME=16:00:00] [STAGE=2]   -- 1 x RTX PRO 6000
#   SMOKE=1 experiments/dec21_progress_goal/finger_side.sh     5 epochs at full size (a resume needs the same env count), no wandb
set -euo pipefail
cd "$(dirname "$0")/../.."
START=${START:-outputs/probe_attempts/seed2_ep6000_full.pth} SECTOR=${SECTOR:-180} WANDB=1 EPOCHS=${EPOCHS:-9000} TIME=${TIME:-16:00:00}
NAME=split_d0d1_goal180_angle_fingerside_sector$SECTOR
[ "${SMOKE:-0}" = 1 ] && NAME=${NAME}_smoke WANDB=0 EPOCHS=6005 TIME=00:40:00
cluster/submit.sh --time=$TIME --no-requeue "--exclude=bos14-node-[030,032,035,036,040,042,047,051,057,059,062,086,092,094,099,100,104,105,109,110,112,116,120,121,123]" \
    env SMOKE=0 LOAD_MODE=resume WANDB=$WANDB RUN_TAG=$NAME experiments/train.sh --task Isaacsimenvs-RigidCloth-Direct-v0 \
    --experiment experiments/dec21_angle_progress/split_angle.yaml --checkpoint "$START" --shape_stats_every 25 env.reward.fold_progress=angle \
    env.fold_pool.goal_task.sector_deg=$SECTOR.0 env.fold_pool.goal_task.sector_centre_deg=50.0 env.termination.gate_curriculum.start_stage=${STAGE:-2} \
    agent.params.seed=2 agent.params.config.max_epochs=$EPOCHS
