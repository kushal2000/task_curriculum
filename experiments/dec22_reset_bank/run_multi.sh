#!/bin/bash
# Scripted initial states (gen_multi.py), one GPU:
#   cluster/submit.sh --time=01:00:00 --job-name=reset_bank experiments/dec22_reset_bank/run_multi.sh --lifter fingers|thumb --other pinch|hold|free [--out <dir>]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec .venv_isaacsim/bin/python experiments/dec22_reset_bank/gen_multi.py --headless "$@"
