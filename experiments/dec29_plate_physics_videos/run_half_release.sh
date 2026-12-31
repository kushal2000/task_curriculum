#!/bin/bash
# cluster/submit.sh --time=00:30:00 --job-name=half_release experiments/dec29_plate_physics_videos/run_half_release.sh ours|kushal <side in cm>
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="/tmp/${USER}_${SLURM_JOB_ID:-local$$}"; mkdir -p "$TMPDIR"
D=experiments/dec29_plate_physics_videos
KUSHAL=""
[ "$1" = kushal ] && KUSHAL="--contact_margin 0 env.sim.dt=0.002083333333 env.decimation=8 env.physx_chain.contact_offset_margin=0.0005 env.hand_sysid=true"
exec .venv_isaacsim/bin/python $D/probe_half_release.py --headless --record --design box2_d0_a100 --side 0.$2 --tests release --grid half_$1_$2 --out $D/results/half_$1_$2cm $KUSHAL
