#!/bin/bash
# The IK feasibility search and its physics check (lift_ik.py), one GPU:
#   cluster/submit.sh --time=01:00:00 --job-name=lift_ik experiments/dec21_nothumb_lift/run_ik.sh [--out <json>]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec .venv_isaacsim/bin/python experiments/dec21_nothumb_lift/lift_ik.py --headless "$@"
