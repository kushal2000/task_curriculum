#!/bin/bash
# Keypoint folding of strips d2 and center_precise_diag d1 from home only (strips_diag_home_only.yaml), Play prior, 1 GPU per run.
#
#   launch_strips_diag_home_only.sh [keypoint_strips_inplace_pinchHold] [keypoint_diag_inplace_pinchHold]      no name: both
#   SEED=1 by default; SMOKE=1: 5 epochs at 192 envs, no wandb
# The runs with the reset bank: launch_strips_diag.sh {strips,diag}_prior_gate_pinchHold
set -euo pipefail
cd "$(dirname "$0")/../.."
RUNS=("$@")
[ $# -gt 0 ] || RUNS=(keypoint_strips_inplace_pinchHold keypoint_diag_inplace_pinchHold)
TIME=60:00:00; [ "${SMOKE:-0}" = 1 ] && TIME=00:40:00
WAIT=0   # the run folder is named by the second: jobs that start together would share it
for run in "${RUNS[@]}"; do
    case "$run" in
        keypoint_strips_inplace_pinchHold) SHEET=("env.fold_pool.shapes=[strips_d2_a100]") ;;
        keypoint_diag_inplace_pinchHold) SHEET=("env.fold_pool.shapes=[]" env.fold_pool.weights=null "env.fold_pool.families=[center_precise_diag]"
                                                "env.fold_pool.family_designs=[d1]" "env.fold_pool.family_aspects=[1.0]") ;;
        *) echo "[launch] unknown run $run" >&2; exit 2 ;;
    esac
    job=$(cluster/submit.sh --time=$TIME --no-requeue --job-name=px_train \
        "--exclude=bos14-node-[030,032,033,035,036,040,042,047,048,049,051,057,058,059,062,068,070,086,092,094,099,100,104,105,109,110,112,116,120,121,123]" \
        bash -c 'sleep "$0"; for k in 1 2 3 4; do "$@" && exit 0; echo "[launch] attempt $k failed"; done; exit 1' $WAIT \
        env TRAIN_AUTO_RESUME=1 SMOKE="${SMOKE:-0}" RUN_TAG="$run" experiments/train.sh --task Isaacsimenvs-RigidCloth-Direct-v0 \
        --experiment experiments/dec27_agentReset/strips_diag_home_only.yaml --shape_stats_every 25 \
        --checkpoint pretrained_policy/flexiv_right_wuji/nov8_dr_friction_0p5.pth "${SHEET[@]}" agent.params.seed="${SEED:-1}")
    echo "$run seed ${SEED:-1} job $job"
    WAIT=$((WAIT + 40))
done
