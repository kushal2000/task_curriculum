#!/bin/bash
# cluster/submit.sh --time=00:30:00 --job-name=kushal_probe experiments/dec29_plate_physics_videos/run_kushal_strips.sh
# 8 strips, 15 cm: Kushal's stiffness (480 Hz, no shell), then the video tiles.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" MUJOCO_GL=egl
export TMPDIR="/tmp/${USER}_${SLURM_JOB_ID:-local$$}"; mkdir -p "$TMPDIR"
D=experiments/dec29_plate_physics_videos; O=$D/results/kushal_$1_15cm
.venv_isaacsim/bin/python $D/probe_kushal_strips.py --headless --record --design strips_d2_a100 --side 0.15 --tests release --release_steps 400 --grid kushal_strips --kushal_design $1 --out $O \
   --contact_margin 0 env.sim.dt=0.002083333333 env.decimation=8 env.physx_chain.contact_offset_margin=0.0005 env.hand_sysid=true
for e in 0 1 2 3; do .venv_isaaclab3/bin/python $D/render_strips_env.py $O $D/results/kushal_$1_$e.mp4 "" 0.26 68 -15 $e; done
