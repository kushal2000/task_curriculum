#!/bin/bash
# probe_pinch.py for runs of launch_strips_diag.sh, one after the other on one GPU, on free sheets with one slide limit.
#   run_probe_pinch.sh <run name>:<job>:<epoch> ...    -> results/pinch/<run>_ep<epoch>/ (pinch.json, episodes/)
#   MAX_SLIDE (default 0.04): a fold counts only if the sheet slid less than this [m]
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
BANK=experiments/dec22_reset_bank/bank
MAX_SLIDE=${MAX_SLIDE:-0.04}
for r in "$@"; do
    IFS=: read -r name job EPOCH <<<"$r"
    ck=$(compgen -G "outputs/*/*/*_$job/nn/snap_*_ep_$EPOCH.pth" | tail -1)
    [ -n "$ck" ] || { echo "[pinch] no checkpoint for $r" >&2; exit 2; }
    case "$name" in
        strips_*) SHEET=("env.fold_pool.shapes=[strips_d2_a100]" env.reset.bank.path=$BANK/strips_d2.pt) ;;
        diag_*) SHEET=("env.fold_pool.shapes=[]" env.fold_pool.weights=null "env.fold_pool.families=[center_precise_diag]" "env.fold_pool.family_designs=[d1]"
                       "env.fold_pool.family_aspects=[1.0]" env.reset.bank.path=$BANK/center_precise_diag_d1.pt) ;;
    esac
    echo "##### $name epoch $EPOCH"
    .venv_isaacsim/bin/python experiments/dec27_agentReset/probe_pinch.py --headless --checkpoint "$ck" --record "${RECORD:-12}" \
        --out "experiments/dec27_agentReset/results/pinch/${name}_ep${EPOCH}" "${SHEET[@]}" env.reward.pinch_rew=25.0 \
        "env.termination.gate_curriculum.max_in_place_dist=[$MAX_SLIDE]" "env.termination.gate_curriculum.slide_penalty_scale=[0.0]"
done
