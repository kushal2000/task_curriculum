#!/bin/bash
# cluster/submit.sh --time=00:40:00 --job-name=strips_probe experiments/dec29_plate_physics_videos/run_strips.sh <design> <side in cm>
# The release test, then its video column (S 0.5 on top, S 1.5 below; same camera as render_stiffness.sh).
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" MUJOCO_GL=egl
export TMPDIR="/tmp/${USER}_${SLURM_JOB_ID:-local$$}"; mkdir -p "$TMPDIR"
D=experiments/dec29_plate_physics_videos; O=$D/results/$1_$2cm
.venv_isaacsim/bin/python $D/probe_strips.py --headless --grid new_strips --design $1 --side 0.$2 --tests release --record --release_steps 240 --out $O
.venv_isaaclab3/bin/python experiments/dec23_hinge_bounce/render_mujoco.py $O/release_175_rec.pkl $D/results/$1_$2.mp4 --envs 0 1 \
   --labels "$2 cm" "$2 cm" --by_plate --views far --no_robot --no_shell --cols 1 --w 480 --h 296 --far 0.5 35 -28 --frames 0 240
