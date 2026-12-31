#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl
D=experiments/dec29_plate_physics_videos
.venv_isaaclab3/bin/python $D/render_six.py $D/results/ours_noshell_six press_edge_30mm $D/results/six_ours_noshell_press_edge_30mm.mp4
