#!/bin/bash
# probe_start_hold.py on one GPU: run_start_hold.sh <strips|diag> <fixed|free> <out dir> [overrides] (the sheets as in launch_strips_diag.sh)
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
BANK=experiments/dec22_reset_bank/bank
case "$1" in
    strips) SHEET=("env.fold_pool.shapes=[strips_d2_a100]" env.reset.bank.path=$BANK/strips_d2.pt) ;;
    diag) SHEET=("env.fold_pool.shapes=[]" env.fold_pool.weights=null "env.fold_pool.families=[center_precise_diag]" "env.fold_pool.family_designs=[d1]"
                 "env.fold_pool.family_aspects=[1.0]" env.reset.bank.path=$BANK/center_precise_diag_d1.pt) ;;
esac
[ "$2" = free ] || { echo "the fixed sheet was removed, run it from the branch yiboc/2026-12-28_snapshot_before_cleanup" >&2; exit 2; }
exec .venv_isaacsim/bin/python experiments/dec27_agentReset/probe_start_hold.py --headless --out "$3" env.reward.pinch_rew=25.0 "${SHEET[@]}" "${@:4}"
