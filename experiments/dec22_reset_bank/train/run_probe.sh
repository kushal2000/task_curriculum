#!/bin/bash
# probe_restore.py on one GPU (see its docstring).
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec .venv_isaacsim/bin/python experiments/dec22_reset_bank/train/probe_restore.py --headless "$@"
