#!/bin/bash
# Light / middle / heavy board of each side's own density range, pressed 20 mm in the middle and 30 mm at the edge.
set -euo pipefail
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl
D=experiments/dec29_plate_physics_videos
for p in press_20mm press_edge_30mm; do
  .venv_isaaclab3/bin/python $D/render_press.py $D/results/ours_press $p $D/results/density_ours_$p.mp4 3 0 1 2 -- "1 kg/m²" "3 kg/m²" "10 kg/m²"
  .venv_isaaclab3/bin/python $D/render_press.py $D/results/kushal_press $p $D/results/density_kushal_$p.mp4 3 0 1 2 -- "0.06 kg/m²" "0.3 kg/m²" "1.5 kg/m²"
done
