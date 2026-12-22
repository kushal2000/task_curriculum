#!/bin/bash
# The static pinch-pose IK (pinch_ik.py), one GPU:
#   cluster/submit.sh --time=01:00:00 --job-name=pinch_ik experiments/dec21_nothumb_lift/run_pinch.sh [--out <json>]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec .venv_isaacsim/bin/python experiments/dec21_nothumb_lift/pinch_ik.py --headless "$@"
