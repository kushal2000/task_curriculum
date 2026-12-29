#!/bin/bash
# physics_probe.py on one GPU:
#   cluster/submit.sh --time=01:00:00 --job-name=hinge_probe experiments/dec23_hinge_bounce/run_probe.sh --grid round1 --out <dir> [hydra overrides]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="/tmp/${USER}_${SLURM_JOB_ID:-local$$}"; mkdir -p "$TMPDIR"
exec .venv_isaacsim/bin/python experiments/dec23_hinge_bounce/physics_probe.py --headless "$@"
