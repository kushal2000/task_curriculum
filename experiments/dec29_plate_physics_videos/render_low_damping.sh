#!/bin/bash
# The damping video's columns: row 1 damping 6e-4 (env 10), row 2 zeta 2 (env 12); both stiffness 5e-2, armature 1e-3 (old values), 3 kg/m^2, from 175 deg.
set -euo pipefail
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl
D=experiments/dec29_plate_physics_videos
for cm in 10 15 25; do
  .venv_isaaclab3/bin/python experiments/dec23_hinge_bounce/render_mujoco.py $D/results/low_damping_${cm}cm/release_175_rec.pkl $D/results/damping_v3_${cm}.mp4 --envs 10 12 \
     --labels "$cm cm" "$cm cm" --views far --no_robot --no_shell --cols 1 --w 480 --h 296 --far 0.5 35 -28 --frames 0 240
done
