#!/bin/bash
# How often a keypoint policy folds strips d2 / center_precise_diag d1 / split d0 without training on them (probe_policy.py, the new
# plate physics, 12 cm gate), one sheet after the other on one GPU. Default: dec21's goal180_angle seed 2, which folds split from home.
#   cluster/submit.sh --time=02:00:00 experiments/dec27_agentReset/probe_split_policy.sh [checkpoint] [name]
set -uo pipefail
cd "$(dirname "$0")/../.."
RUN=0_pxpool_split_d0d1_goal180_angle_continue_s2_460509
CKPT="${1:-outputs/2026-12-22/11-47-01/$RUN/nn/snap_${RUN}_ep_7200.pth}"
NAME="${2:-goal180_angle_s2_ep7200}"
BANK=experiments/dec22_reset_bank/bank
probe() {   # <sheet> <recipe> [overrides]
    local sheet="$1" recipe="$2"; shift 2
    local out="experiments/dec27_agentReset/results/untrained/$NAME/$sheet"
    for attempt in 1 2 3; do
        experiments/dec27_agentReset/run_probe.sh --experiment "experiments/dec27_agentReset/$recipe.yaml" --checkpoint "$CKPT" \
            --num_envs 4096 --home_share 0.5 --record 12 --out "$out" "$@"
        [ -s "$out/probe.json" ] && return
        echo "[probe_split_policy] $sheet attempt $attempt failed"
    done
}
probe strips strips_diag_keypoint "env.fold_pool.shapes=[strips_d2_a100]" env.reset.bank.path=$BANK/strips_d2.pt
probe diag strips_diag_keypoint "env.fold_pool.shapes=[]" "env.fold_pool.families=[center_precise_diag]" "env.fold_pool.family_designs=[d1]" \
    "env.fold_pool.family_aspects=[1.0]" env.reset.bank.path=$BANK/center_precise_diag_d1.pt
probe split bank_keypoint
