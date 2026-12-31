#!/bin/bash
# probe_four.py at the 2 cm limit (GATE) for the AgentReset run and the home-only run of one sheet, one after the other on one GPU.
#   run_four.sh split|strips|diag [epoch]       -> results/<sheet>_{agentReset,homeOnly}_ep<epoch>/
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
sheet=$1 EPOCH=${2:-9000} GATE=${GATE:-0.02}
BANK=experiments/dec22_reset_bank/bank
case "$sheet" in
    split) JOBS=(476141 476142) EXP=experiments/dec28_split_agentReset/keypoint_split.yaml SHEET=() ;;
    strips) JOBS=(476170 476175) EXP=experiments/dec27_agentReset/strips_diag_keypoint.yaml
            SHEET=("env.fold_pool.shapes=[strips_d2_a100]" env.reset.bank.path=$BANK/strips_d2.pt) ;;
    diag) JOBS=(476210 476176) EXP=experiments/dec27_agentReset/strips_diag_keypoint.yaml
          SHEET=("env.fold_pool.shapes=[]" env.fold_pool.weights=null "env.fold_pool.families=[center_precise_diag]" "env.fold_pool.family_designs=[d1]"
                 "env.fold_pool.family_aspects=[1.0]" env.reset.bank.path=$BANK/center_precise_diag_d1.pt) ;;
esac
names=(agentReset homeOnly)
for i in 0 1; do
    ck=$(compgen -G "outputs/*/*/*_${JOBS[$i]}/nn/snap_*_ep_$EPOCH.pth" | tail -1)
    out=experiments/dec29_agentReset_review/results/${sheet}_${names[$i]}_ep${EPOCH}_four_slide$GATE
    for try in 1 2 3; do
        .venv_isaacsim/bin/python experiments/dec29_agentReset_review/probe_four.py --headless --record ${RECORD:-16} --experiment $EXP --checkpoint "$ck" --out "$out" \
            "env.termination.gate_curriculum.max_in_place_dist=[$GATE]" "env.termination.gate_curriculum.slide_penalty_scale=[0.0]" ${SHEET[@]+"${SHEET[@]}"}
        [ -s "$out/outcomes.json" ] && break
    done
done
