#!/bin/bash
# Keypoint trainings that start part of their episodes from the reset bank (bank_keypoint.yaml), 1 GPU per run.
#
#   experiments/dec27_agentReset/launch.sh <data>_<setting> ...      e.g. pinch_hand_velocity_scratch; no name: all nine (from scratch, no prior)
#     data     pinch | lift | mix        the bank's groups: pinch only, hold + lift only, half each
#     setting  hand_velocity_scratch     the hand's action is a velocity like the arm's (at most 0.03 rad per step), no prior
#              hand_absolute_scratch     the hand's action is an absolute position (the usual one), no prior
#              hand_velocity_scratch_no_approach    the first, without the fingertip approach reward
#   SUFFIX=_lowstates   added to the run tag (round 2: the bank with the low states of gen_multi.py --withdraw)
#   SEEDS="1" by default; SMOKE=1: 5 epochs at 192 envs, no wandb
set -euo pipefail
cd "$(dirname "$0")/../.."
declare -A DATA=([pinch]="{pinch:1.0,lift:0.0}" [lift]="{pinch:0.0,lift:1.0}" [mix]="{pinch:0.5,lift:0.5}")
SETTINGS=(hand_absolute_scratch)
RUNS=("$@")
if [ $# -eq 0 ]; then for d in pinch lift mix; do for s in "${SETTINGS[@]}"; do RUNS+=("${d}_$s"); done; done; fi
TIME=30:00:00; [ "${SMOKE:-0}" = 1 ] && TIME=00:40:00
WAIT=0   # the run folder is named by the second: jobs that start together would share it
for run in "${RUNS[@]}"; do
    data=${run%%_*} setting=${run#*_}
    [ -n "${DATA[$data]+x}" ] || { echo "[launch] unknown data in $run" >&2; exit 2; }
    EXTRA=("env.reset.bank.group_weights=${DATA[$data]}")
    case "$setting" in
        hand_velocity_scratch*) echo "[launch] $run: the velocity hand was removed, run it from the branch yiboc/2026-12-28_snapshot_before_cleanup" >&2; exit 2 ;;
        hand_absolute_scratch) ;;
        *) echo "[launch] unknown setting in $run" >&2; exit 2 ;;
    esac
    for seed in ${SEEDS:-1}; do
        job=$(cluster/submit.sh --time=$TIME --no-requeue --job-name=px_train \
            "--exclude=bos14-node-[030,032,033,035,036,040,042,047,051,057,058,059,062,068,086,092,094,099,100,104,105,109,110,112,116,120,121,123]" \
            bash -c 'sleep "$0"; exec "$@"' $WAIT env SMOKE="${SMOKE:-0}" RUN_TAG="bank_$run${SUFFIX:-}" experiments/train.sh \
            --task Isaacsimenvs-RigidCloth-Direct-v0 --experiment experiments/dec27_agentReset/bank_keypoint.yaml \
            "${EXTRA[@]}" agent.params.seed=$seed agent.params.config.max_epochs=${EPOCHS:-3000})
        echo "bank_$run${SUFFIX:-} seed $seed job $job"
        WAIT=$((WAIT + 40))
    done
done
