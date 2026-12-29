#!/bin/bash
# Does the point-cloud fold policy learn faster with physics at 480 Hz? The policy stays at 60 Hz (decimation 8).
# Everything else is sector120_tilt30_faredge_lagging (dec22_goal180_angle_pc/launch_rl.sh), whose seeds 1 and 2 at 120 Hz with
# 8 solver iterations (jobs 460721, 460722) are the baseline.
#   experiments/dec23_physics_hz/launch.sh 480hz_it2     2 iterations per physics step: as many per policy step as the baseline
#   experiments/dec23_physics_hz/launch.sh 480hz_it8     8 iterations: four times as many
#   SMOKE=1 ... launch.sh <run>      12 epochs at full size, no wandb, seed 1
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${1:?480hz_it2 | 480hz_it8}" in
    480hz_it2) IT=2 ;;
    480hz_it8) IT=8 ;;
    *) echo "unknown run $1" >&2; exit 2 ;;
esac
TAG=goal180_pcrl_split_tilt30_faredge_lagging_$1
PHYSICS=(env.sim.dt=0.00208333333 env.decimation=8 env.sim.render_interval=8 env.physx_chain.solver_position_iterations=$IT
         env.sim.physx.min_position_iteration_count=$IT env.sim.physx.max_position_iteration_count=$IT)
SEEDS=${SEEDS:-1 2} FREEZE=50 WANDB=1 VIEWER=1 TIME=36:00:00 EPOCHS=3000
if [ "${SMOKE:-0}" = 1 ]; then TAG=${TAG}_smoke SEEDS=1 FREEZE=3 WANDB=0 VIEWER=0 TIME=01:30:00 EPOCHS=12; fi
# The run folder is named by the second, so jobs that start together would share it: each waits 40 s more.
WAIT=${WAIT:-0}
for seed in $SEEDS; do
    cluster/submit.sh --time=$TIME --no-requeue --job-name=px_train \
        "--exclude=bos14-node-[030,031,032,033,035,036,040,042,047,051,057,058,059,062,068,086,092,094,099,100,104,105,109,110,112,116,120,121,123]" \
        bash -c 'sleep "$0"; exec "$@"' $WAIT env SMOKE=0 WANDB=$WANDB VIEWER=$VIEWER RUN_TAG=$TAG experiments/train.sh --task Isaacsimenvs-RigidCloth-Direct-v0 \
        --experiment experiments/dec22_goal180_angle_pc/goal180_angle_pc_rl.yaml \
        --checkpoint outputs/intersect_start/rlDagger/play_pc_real_rl_from_dagger_ep55000_fp16.pth \
        --pc_actor_freeze_epochs $FREEZE --shape_stats_every 25 agent.params.seed=$seed agent.params.config.max_epochs=$EPOCHS \
        env.reward.progress_max_tilt_deg=30.0 env.reward.approach_target=far_edge env.reward.angle_pieces=lagging "${PHYSICS[@]}"
    WAIT=$((WAIT + 40))
done
