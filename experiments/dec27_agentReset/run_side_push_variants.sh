#!/bin/bash
# side_push_variants.py on one GPU (see its docstring)
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec .venv_isaacsim/bin/python experiments/dec27_agentReset/side_push_variants.py --headless "$@"
