#!/bin/bash
# Point-cloud RL on the new plate physics, from the point-cloud Play prior, 1 x RTX PRO 6000 per seed (README.md).
#   experiments/dec26_new_plate_physics/launch.sh top2bottom_3fingers_hold120    folds towards the robot (90 +- 60 deg)
#   experiments/dec26_new_plate_physics/launch.sh top2bottom_anyfinger_hold30    ... no finger condition, held 30 steps
#   experiments/dec26_new_plate_physics/launch.sh alldirs_anyfinger_hold30       the same, every direction
#   (alldirs_anyfinger_hold30_fixedsheet: only on the branch yiboc/2026-12-28_snapshot_before_cleanup)
#   <run>_faredge                                                                any of them with approach_target far_edge: four fingers led
#                                                  to the moving half's far edge, the thumb not (instead of all five to its centre)
#   CONTINUE=<epoch> SEEDS=<seed> RUN_DIR=<a run's folder> ... launch.sh <run>     that run on from its newest full checkpoint to <epoch>
#   SEEDS="1 2" by default; SMOKE=1: 8 epochs at full size, seed 1, no wandb
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN=${1:?run name, see the header}
SEEDS=${SEEDS:-1 2}
ANYFINGER_HOLD30=(env.multi_finger.hold_fingers=0 env.termination.success_steps=30)
case "${RUN%_faredge}" in
    top2bottom_3fingers_hold120) EXTRA=() ;;
    top2bottom_anyfinger_hold30) EXTRA=("${ANYFINGER_HOLD30[@]}") ;;
    alldirs_anyfinger_hold30) EXTRA=("${ANYFINGER_HOLD30[@]}" env.fold_pool.goal_task.sector_deg=360.0) ;;
    alldirs_anyfinger_hold30_fixedsheet) echo "$RUN: the fixed sheet was removed, run it from the branch yiboc/2026-12-28_snapshot_before_cleanup" >&2; exit 2 ;;
    *) echo "unknown run $RUN" >&2; exit 2 ;;
esac
if [[ "$RUN" == *_faredge ]]; then EXTRA+=(env.reward.approach_target=far_edge); fi
TAG=split_newplates_goal180_$RUN WANDB=1 VIEWER=1 TIME=36:00:00
START=(--checkpoint outputs/intersect_start/rlDagger/play_pc_real_rl_from_dagger_ep55000_fp16.pth)
if [ -n "${CONTINUE:-}" ]; then        # optimizer, critic and epoch come with a full checkpoint; the curriculum stages do not, so they are passed on
    LAST=$(ls -t "${RUN_DIR:?}"/nn/last_*.pth "$RUN_DIR"/nn/periodic_*.pth 2>/dev/null | head -1 || true); [ -n "$LAST" ] || { echo "no full checkpoint in $RUN_DIR" >&2; exit 2; }
    START=(--checkpoint "$LAST" --checkpoint_load_mode resume) FREEZE=0 TAG=${TAG}_to$CONTINUE
    EXTRA+=(agent.params.config.max_epochs=$CONTINUE)
    stage() { tail -1 "$RUN_DIR/shape_stats.jsonl" | grep -oP "\"$1\": \\K[0-9]+" || true; }
    G=$(stage gate_stage)
    # A start's first finished episodes are mostly quick folds (all envs begin together), which can advance the gate too early: longer windows.
    if [ -n "$G" ]; then EXTRA+=(env.termination.gate_curriculum.start_stage=$G env.termination.gate_curriculum.window_episodes=200000); fi
    echo "from $LAST, gate stage ${G:--}"
fi
if [ "${SMOKE:-0}" = 1 ]; then TAG=${TAG}_smoke SEEDS=1 WANDB=0 VIEWER=0 TIME=01:00:00; EXTRA+=(agent.params.config.max_epochs=8); FREEZE=3; fi
# A start can die on the GPU (PhysX, or 'CUDA error: invalid argument' in torch.compile's first pass): the job tries up to 4 times,
# each from its own newest full checkpoint (TRAIN_AUTO_RESUME).
# WAIT [s]: the run folder is named by the second, so jobs that start together would share it; each seed waits 40 s more.
WAIT=${WAIT:-0}
for seed in $SEEDS; do
    job=$(cluster/submit.sh --time=$TIME --no-requeue --job-name=px_train \
        "--exclude=bos14-node-[048,049,070,030,032,033,035,036,040,042,047,051,057,058,059,062,068,086,092,094,099,100,104,105,109,110,112,116,120,121,123]" \
        bash -c 'sleep "$0"; for k in 1 2 3 4; do "$@" && exit 0; echo "[launch] attempt $k failed"; done; exit 1' $WAIT env TRAIN_AUTO_RESUME=1 SMOKE=0 WANDB=$WANDB VIEWER=$VIEWER RUN_TAG=$TAG experiments/train.sh \
        --task Isaacsimenvs-RigidCloth-Direct-v0 \
        --experiment experiments/dec26_new_plate_physics/split_goal180_pcrl_newplates.yaml \
        "${START[@]}" \
        --pc_actor_freeze_epochs ${FREEZE:-50} --shape_stats_every 25 agent.params.seed=$seed ${EXTRA[@]+"${EXTRA[@]}"})
    echo "$TAG seed $seed job $job"
    WAIT=$((WAIT + 40))
done
