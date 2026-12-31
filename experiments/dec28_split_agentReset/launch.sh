#!/bin/bash
# Keypoint folding of split d0 in all four directions (keypoint_split.yaml), from the Play prior, 1 GPU per run.
#
#   launch.sh [keypoint_split_agentReset_inplace_pinch] [keypoint_split_inplace_pinch]      no name: both
#     keypoint_split_agentReset_inplace_pinch             starts: home 25 %, flat 25 %, lifted pinch 50 %
#     keypoint_split_inplace_pinch    the same without the reset bank: every start from home
#   SEED=1 by default; SMOKE=1: 5 epochs at 192 envs, no wandb
set -euo pipefail
cd "$(dirname "$0")/../.."
RUNS=("$@")
[ $# -gt 0 ] || RUNS=(keypoint_split_agentReset_inplace_pinch keypoint_split_inplace_pinch)
TIME=48:00:00; [ "${SMOKE:-0}" = 1 ] && TIME=00:40:00
WAIT=0   # the run folder is named by the second: jobs that start together would share it
for run in "${RUNS[@]}"; do
    case "$run" in
        keypoint_split_agentReset_inplace_pinch) ARGS=() ;;
        keypoint_split_inplace_pinch) ARGS=(env.reset.bank.path=null) ;;
        *) echo "[launch] unknown run $run" >&2; exit 2 ;;
    esac
    job=$(cluster/submit.sh --time=$TIME --no-requeue --job-name=px_train \
        "--exclude=bos14-node-[030,032,033,035,036,040,042,047,048,049,051,057,058,059,062,068,070,086,092,094,099,100,104,105,109,110,112,116,120,121,123]" \
        bash -c 'sleep "$0"; for k in 1 2 3 4; do "$@" && exit 0; echo "[launch] attempt $k failed"; done; exit 1' $WAIT \
        env TRAIN_AUTO_RESUME=1 SMOKE="${SMOKE:-0}" RUN_TAG="$run" experiments/train.sh --task Isaacsimenvs-RigidCloth-Direct-v0 \
        --experiment experiments/dec28_split_agentReset/keypoint_split.yaml --shape_stats_every 25 \
        --checkpoint pretrained_policy/flexiv_right_wuji/nov8_dr_friction_0p5.pth ${ARGS[@]+"${ARGS[@]}"} agent.params.seed="${SEED:-1}")
    echo "$run seed ${SEED:-1} job $job"
    WAIT=$((WAIT + 40))
done
