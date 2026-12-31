#!/bin/bash
# The damping video's tiles: box2 let go at 90 deg, half speed. Old k 5e-2 c 6e-4; new S 1 zeta 2; Kushal's softest (tau 0.1) and stiffest (tau 0.6) hinge.
set -euo pipefail
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl
D=experiments/dec29_plate_physics_videos; R=$D/results
for cm in 10 15 25; do
  r() { .venv_isaaclab3/bin/python $D/render_half_release.py $R/half_$1_${cm}cm release_90 $R/half_$2_$cm.mp4 "$cm cm" $3; }
  r ours old 7; r ours new 13; r kushal kushal_soft 0; r kushal kushal_stiff 5
done
