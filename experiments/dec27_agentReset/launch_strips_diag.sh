#!/bin/bash
# Keypoint folding of strips d2 and center_precise_diag d1 (strips_diag_keypoint.yaml), 1 GPU and 1 seed per run.
#
#   launch_strips_diag.sh <sheet>_<run> ...      e.g. strips_prior_gate_pinch; no name: the gate runs of the first batch. *_fixed_*: only on the branch
#   yiboc/2026-12-28_snapshot_before_cleanup
#     sheet   strips | diag
#     run     prior_fixed_pinch           Play prior, sheet fixed first, pinch reward
#             prior_fixed_nopinch         ... without the pinch reward
#             prior_gate_pinch            Play prior, free sheet from the start, the in-place gate tightened later
#             prior_gate_nopinch
#             scratch_fixed_pinch         no prior
#             prior_fixed_pinch_centre    the first with the old approach target (all five fingertips to the moving half's centre)
#   Second batch, once scratch_fixed_pinch folds from home: scratch_fixed_nopinch, scratch_gate_pinch, scratch_gate_nopinch.
#   Round 2: splitpolicy_gate_nopinch, and splitpolicy_ with any other curriculum / reward: from the policy that folds split.
#   Round 3: diagpolicy_gate_pinch: from the newest snapshot of diag_prior_gate_pinch (the log's [px_train] prior= line says which).
#   Round 5: strips_splitpolicy_gate_nopinch_slide: the slide penalty (200 per m) from the start, not only from the 9 cm gate on.
#   pinchHold (2026-12-28): prior_gate_pinchHold = prior_gate_pinch plus the fold progress x 1.5 / 2 / 2.5 while the thumb and 1 / 2 / 3+ fingers
#     pinch the moving half, below 120 deg (reward.pinch_hold_weights). Run name: keypoint_<sheet>_agentReset_inplace_pinchHold.
#   SEED=1 by default; SMOKE=1: 5 epochs at 192 envs, no wandb; PARTITION=gpu_5090 for the RTX 5090 nodes
set -euo pipefail
cd "$(dirname "$0")/../.."
BANK=experiments/dec22_reset_bank/bank
SPLIT_RUN=0_pxpool_split_d0d1_goal180_angle_continue_s2_460509   # dec21's goal180_angle seed 2: folds the split sheet from home
SPLIT_POLICY=outputs/2026-12-22/11-47-01/$SPLIT_RUN/nn/snap_${SPLIT_RUN}_ep_7200.pth
declare -A SHEET=(
    [strips]="env.fold_pool.shapes=[strips_d2_a100] env.reset.bank.path=$BANK/strips_d2.pt"
    [diag]="env.fold_pool.shapes=[] env.fold_pool.weights=null env.fold_pool.families=[center_precise_diag] env.fold_pool.family_designs=[d1] env.fold_pool.family_aspects=[1.0] env.reset.bank.path=$BANK/center_precise_diag_d1.pt"
)
DIAG_SNAPS='outputs/*/*/0_pxpool_diag_prior_gate_pinch_s1_473885/nn/snap_*.pth'   # diag_prior_gate_pinch: Play prior, folds diag from home on a free sheet
RUNS=("$@")
if [ $# -eq 0 ]; then
    for r in prior_gate_pinch prior_gate_nopinch; do
        RUNS+=("strips_$r" "diag_$r")
    done
fi
TIME=60:00:00; [ "${SMOKE:-0}" = 1 ] && TIME=00:40:00
GPU=(); [ "${PARTITION:-}" = gpu_5090 ] && GPU=(--partition=gpu_5090 --gres=gpu:rtx5090:1 --mem=88G)
WAIT=0   # the run folder is named by the second: jobs that start together would share it
for run in "${RUNS[@]}"; do
    IFS=_ read -r sheet start curriculum reward approach <<<"$run"
    TAG="$run"
    [ -n "${SHEET[$sheet]+x}" ] || { echo "[launch] unknown sheet in $run" >&2; exit 2; }
    read -r -a ARGS <<<"${SHEET[$sheet]}"
    case "$start" in
        prior) ARGS+=(--checkpoint pretrained_policy/flexiv_right_wuji/nov8_dr_friction_0p5.pth) ;;
        scratch) ;;
        splitpolicy) ARGS+=(--checkpoint "$SPLIT_POLICY") ;;
        diagpolicy) ARGS+=(--checkpoint "$(ls -v $DIAG_SNAPS | tail -1)") ;;
        *) echo "[launch] unknown start in $run" >&2; exit 2 ;;
    esac
    case "$curriculum" in
        fixed) echo "[launch] $run: the fixed sheet was removed, run it from the branch yiboc/2026-12-28_snapshot_before_cleanup" >&2; exit 2 ;;
        gate) ;;
        *) echo "[launch] unknown curriculum in $run" >&2; exit 2 ;;
    esac
    case "$reward" in
        pinch) ARGS+=(env.reward.pinch_rew=25.0) ;;
        nopinch) ;;
        pinchHold) ARGS+=(env.reward.pinch_rew=25.0 "env.reward.pinch_hold_weights=[1.0,1.5,2.0,2.5]"); TAG="keypoint_${sheet}_agentReset_inplace_pinchHold" ;;
        *) echo "[launch] unknown reward in $run" >&2; exit 2 ;;
    esac
    case "$approach" in
        "") ;;
        centre) ARGS+=(env.reward.approach_target=moving_centre) ;;
        slide) ARGS+=("env.termination.gate_curriculum.slide_penalty_scale=[200.0,200.0,400.0,600.0,800.0,1000.0]") ;;
        *) echo "[launch] unknown approach in $run" >&2; exit 2 ;;
    esac
    job=$(cluster/submit.sh --time=$TIME --no-requeue --job-name=px_train "${GPU[@]+"${GPU[@]}"}" \
        "--exclude=bos14-node-[030,032,033,035,036,040,042,047,048,049,051,057,058,059,062,068,070,082,086,092,094,099,100,104,105,109,110,112,116,120,121,123]" \
        bash -c 'sleep "$0"; for k in 1 2 3 4; do "$@" && exit 0; echo "[launch] attempt $k failed"; done; exit 1' $WAIT \
        env TRAIN_AUTO_RESUME=1 SMOKE="${SMOKE:-0}" RUN_TAG="$TAG" experiments/train.sh --task Isaacsimenvs-RigidCloth-Direct-v0 \
        --experiment experiments/dec27_agentReset/strips_diag_keypoint.yaml --shape_stats_every 25 "${ARGS[@]}" agent.params.seed="${SEED:-1}")
    echo "$run seed ${SEED:-1} job $job"
    WAIT=$((WAIT + 40))
done
