#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl
D=experiments/dec29_plate_physics_videos
for s in ours kushal; do .venv_isaaclab3/bin/python $D/render_thick.py $D/results/${s}_thick press_20mm $D/results/thick_side_$s.mp4; done
