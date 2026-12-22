#!/bin/bash
# closure_probe.py, one GPU, a few minutes:
#   cluster/submit.sh --time=00:40:00 --job-name=closure_probe experiments/dec21_angle_progress/run_probe.sh [--out <json>] [hydra overrides]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec .venv_isaacsim/bin/python experiments/dec21_angle_progress/closure_probe.py --headless "$@"
