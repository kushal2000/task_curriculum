#!/bin/bash
# cluster/submit.sh --time=00:10:00 --job-name=old_new_render experiments/dec29_plate_physics_videos/render_strips.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl
D=experiments/dec29_plate_physics_videos
r() { .venv_isaaclab3/bin/python $D/render_strips.py $D/results/strips_d2_a100_$1cm $D/results/strips_row_$1.mp4 "$1 cm" $2 68 -15; }
r 10 0.19; r 15 0.26; r 25 0.40
