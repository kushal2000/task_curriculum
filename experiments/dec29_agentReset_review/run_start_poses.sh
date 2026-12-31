#!/bin/bash
# start_poses.py on one GPU
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec .venv_isaacsim/bin/python experiments/dec29_agentReset_review/start_poses.py --headless "env.fold_pool.shapes=[strips_d2_a100]" \
    "env.fold_pool.size_range=[0.17,0.17]" env.reset.bank.path=experiments/dec22_reset_bank/bank/strips_d2.pt "$@"
