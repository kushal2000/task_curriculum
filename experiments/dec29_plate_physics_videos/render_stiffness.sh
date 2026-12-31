#!/bin/bash
# The stiffness video's columns: row 1 every hinge value old (env 5), rows 2 and 3 new at S 0.5 and 1.5 (envs 1, 2). 3 kg/m^2, from 175 deg.
set -euo pipefail
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl
D=experiments/dec29_plate_physics_videos
for cm in 10 15 25; do
  .venv_isaaclab3/bin/python experiments/dec23_hinge_bounce/render_mujoco.py $D/results/${cm}cm/release_175_rec.pkl $D/results/stiffness_v2_${cm}.mp4 --envs 5 1 2 \
     --labels "$cm cm" "$cm cm" "$cm cm" --views far --no_robot --no_shell --cols 1 --w 480 --h 296 --far 0.5 35 -28 --frames 0 240
done
