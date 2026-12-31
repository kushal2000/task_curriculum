#!/bin/bash
# start_poses.py on strips, on one GPU -> results/start_poses_strips/
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec .venv_isaacsim/bin/python experiments/dec29_agentReset_review/start_poses.py --headless --out experiments/dec29_agentReset_review/results/start_poses_strips \
    "env.fold_pool.shapes=[strips_d2_a100]" env.reset.bank.path=experiments/dec22_reset_bank/bank/strips_d2.pt
