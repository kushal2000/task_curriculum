#!/bin/bash
# Kushal's rows: stiffest hinge allowed at each size (0.3 kg/m^2, bending time 0.1 s), released from 175 deg and from 60 deg.
set -euo pipefail
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl
D=experiments/dec29_plate_physics_videos
for cm in 10 15 25; do for deg in 175 60; do
  .venv_isaaclab3/bin/python $D/render_folded.py $D/results/kushal_release_${cm}cm release_${deg} $D/results/kushal_release_${cm}_${deg}.mp4 "$cm cm"
done; done
