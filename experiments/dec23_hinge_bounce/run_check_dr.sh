#!/bin/bash
# check_training_dr.py on one GPU:
#   cluster/submit.sh --time=00:30:00 --job-name=hinge_dr_check experiments/dec23_hinge_bounce/run_check_dr.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="/tmp/${USER}_${SLURM_JOB_ID:-local$$}"; mkdir -p "$TMPDIR"
exec .venv_isaacsim/bin/python experiments/dec23_hinge_bounce/check_training_dr.py --headless "$@"
