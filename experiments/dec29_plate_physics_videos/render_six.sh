#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl
D=experiments/dec29_plate_physics_videos
for w in ours kushal; do for p in press_20mm press_edge_30mm; do .venv_isaaclab3/bin/python $D/render_six.py $D/results/${w}_six $p $D/results/six_${w}_$p.mp4; done; done
