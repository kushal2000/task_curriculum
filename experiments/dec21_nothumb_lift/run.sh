#!/bin/bash
# The scripted no-thumb lift test (lift_probe.py), one GPU, a few minutes:
#   cluster/submit.sh --time=01:30:00 --job-name=lift_probe experiments/dec21_nothumb_lift/run.sh --mode raised|flat [--contact_margin 0.005] [--out <json>]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec .venv_isaacsim/bin/python experiments/dec21_nothumb_lift/lift_probe.py --headless "$@"
