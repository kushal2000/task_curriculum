#!/bin/bash
# probe_checkpoints.py at a fixed slide limit (GATE, 4 cm) for one run: run_checkpoints.sh split|strips|diag agentReset|homeOnly <epoch> ...
#   -> results/curves/fixed_<sheet>_<run>/ep_<epoch>.npz; an epoch that is there is skipped
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
sheet=$1 run=$2 GATE=${GATE:-0.04}; shift 2
BANK=experiments/dec22_reset_bank/bank EXP=experiments/dec27_agentReset/strips_diag_keypoint.yaml
case "$sheet" in
    split) JOBS=(476141 476142) EXP=experiments/dec28_split_agentReset/keypoint_split.yaml SHEET=() ;;
    strips) JOBS=(476170 476175) SHEET=("env.fold_pool.shapes=[strips_d2_a100]" env.reset.bank.path=$BANK/strips_d2.pt) ;;
    diag) JOBS=(476210 476176)
          SHEET=("env.fold_pool.shapes=[]" env.fold_pool.weights=null "env.fold_pool.families=[center_precise_diag]" "env.fold_pool.family_designs=[d1]"
                 "env.fold_pool.family_aspects=[1.0]" env.reset.bank.path=$BANK/center_precise_diag_d1.pt) ;;
esac
job=${JOBS[0]}; [ "$run" = homeOnly ] && job=${JOBS[1]}
out=experiments/dec29_agentReset_review/results/curves/fixed_${sheet}_$run
for try in 1 2 3; do
    ck=()
    for e in "$@"; do [ -s "$out/ep_$(printf %05d "$e").npz" ] || ck+=("$(compgen -G "outputs/*/*/*_$job/nn/snap_*_ep_$e.pth" | tail -1)"); done
    [ ${#ck[@]} -eq 0 ] && exit 0
    .venv_isaacsim/bin/python experiments/dec29_agentReset_review/probe_checkpoints.py --headless --experiment $EXP --checkpoints "${ck[@]}" --out "$out" \
        "env.termination.gate_curriculum.max_in_place_dist=[$GATE]" "env.termination.gate_curriculum.slide_penalty_scale=[0.0]" ${SHEET[@]+"${SHEET[@]}"}
done
