#!/bin/bash
# cluster/submit.sh --time=00:40:00 --job-name=old_new_probe experiments/dec29_plate_physics_videos/run.sh <side in cm>
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="/tmp/${USER}_${SLURM_JOB_ID:-local$$}"; mkdir -p "$TMPDIR"
exec .venv_isaacsim/bin/python experiments/dec29_plate_physics_videos/probe_old_new.py --headless --grid old_new_$1 --design box2_d0_a100 \
    --side 0.$1 --tests release --record --release_steps 240 --out experiments/dec29_plate_physics_videos/results/$1cm
