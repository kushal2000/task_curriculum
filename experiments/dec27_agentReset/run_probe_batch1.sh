#!/bin/bash
# probe_policy.py for runs of launch_strips_diag.sh, one after the other on one GPU, on free sheets.
#   MAX_SLIDE=0.06: a fold counts only if the sheet slid less than this [m] (default: the 12 cm of the yaml); the folder gets _slide0.06
#   run_probe_batch1.sh <run name>:<job>:<epoch> ...       -> results/batch1/<run>_ep<epoch>_free/ (4 recorded episodes per kind of start)
set -uo pipefail
cd "$(dirname "$0")/../.."
BANK=experiments/dec22_reset_bank/bank
for r in "$@"; do                                     # all the checkpoints must be there before the first one runs
    IFS=: read -r name job EPOCH <<<"$r"
    compgen -G "outputs/*/*/*_$job/nn/snap_*_ep_$EPOCH.pth" >/dev/null || { echo "[probe] no checkpoint for $r" >&2; exit 2; }
done
for r in "$@"; do
    IFS=: read -r name job EPOCH <<<"$r"
    ck=$(compgen -G "outputs/*/*/*_$job/nn/snap_*_ep_$EPOCH.pth" | tail -1)
    case "$name" in
        strips_*) SHEET=("env.fold_pool.shapes=[strips_d2_a100]" env.reset.bank.path=$BANK/strips_d2.pt) ;;
        diag_*) SHEET=("env.fold_pool.shapes=[]" env.fold_pool.weights=null "env.fold_pool.families=[center_precise_diag]" "env.fold_pool.family_designs=[d1]"
                       "env.fold_pool.family_aspects=[1.0]" env.reset.bank.path=$BANK/center_precise_diag_d1.pt) ;;
    esac
    ARGS=("${SHEET[@]}")
    [ -n "${MAX_SLIDE:-}" ] && ARGS+=("env.termination.gate_curriculum.max_in_place_dist=[$MAX_SLIDE]" "env.termination.gate_curriculum.slide_penalty_scale=[0.0]")
    echo "##### $name epoch $EPOCH"
    experiments/dec27_agentReset/run_probe.sh --experiment experiments/dec27_agentReset/strips_diag_keypoint.yaml --checkpoint "$ck" --num_envs 4096 --home_share 0.5 --record 4 \
        --out "experiments/dec27_agentReset/results/batch1/${name}_ep${EPOCH}_free${MAX_SLIDE:+_slide$MAX_SLIDE}" "${ARGS[@]}"
done
