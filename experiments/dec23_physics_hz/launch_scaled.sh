#!/bin/bash
# 120 vs 480 Hz again, now with hinges relative to each sheet's weight and size (scaled_hinge/sitecustomize.py; the range is
# dec23_hinge_bounce's). Otherwise as launch.sh: sector120_tilt30_faredge_lagging from the Play prior, policy at 60 Hz.
#   experiments/dec23_physics_hz/launch_scaled.sh 120hz_it8 | 480hz_it8      SEEDS="1 2", EPOCHS=3000, WAIT=<s>
#   SMOKE=1 ... launch_scaled.sh <run>      12 epochs at full size, no wandb, seed 1
set -euo pipefail
cd "$(dirname "$0")/../.."
source experiments/dec23_physics_hz/runs.sh "$1"
SEEDS=${SEEDS:-1 2} FREEZE=50 WANDB=1 VIEWER=1 TIME=36:00:00 EPOCHS=${EPOCHS:-3000}
if [ "${SMOKE:-0}" = 1 ]; then TAG=${TAG}_smoke SEEDS=1 FREEZE=3 WANDB=0 VIEWER=0 TIME=01:30:00 EPOCHS=12; fi
WAIT=${WAIT:-0}    # run folders are named by the second: each job starts 40 s after the one before
for seed in $SEEDS; do
    cluster/submit.sh --time=$TIME --no-requeue --job-name=px_train \
        "--exclude=bos14-node-[030,031,032,033,035,036,040,042,047,051,057,058,059,062,068,086,092,094,099,100,104,105,109,110,112,116,120,121,123]" \
        bash -c 'sleep "$0"; exec "$@"' $WAIT env "${SCALED_ENV[@]}" SMOKE=0 WANDB=$WANDB VIEWER=$VIEWER RUN_TAG=$TAG experiments/train.sh "${TRAIN[@]}" \
        --checkpoint outputs/intersect_start/rlDagger/play_pc_real_rl_from_dagger_ep55000_fp16.pth \
        --pc_actor_freeze_epochs $FREEZE agent.params.seed=$seed agent.params.config.max_epochs=$EPOCHS
    WAIT=$((WAIT + 40))
done
