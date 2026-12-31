#!/bin/bash
# One mp4 per sheet size and parameter (columns are stacked afterwards with ffmpeg), 3 kg/m^2, released from 175 deg.
set -euo pipefail
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl
D=experiments/dec29_plate_physics_videos
R=experiments/dec23_hinge_bounce/render_mujoco.py
.venv_isaacsim/bin/python -c "
import numpy as np, json
for c in (10,15,25):
    z=np.load(f'$D/results/{c}cm/release_175.npz',allow_pickle=True); print(c, json.loads(str(z['marks'])), z['hinge'].shape)"
r() { # cm name envs labels...
  local cm=$1 name=$2 envs=$3; shift 3
  local rel=$(.venv_isaacsim/bin/python -c "
import numpy as np, json; print(json.loads(str(np.load('$D/results/${cm}cm/release_175.npz',allow_pickle=True)['marks']))['release'])")
  .venv_isaaclab3/bin/python $R $D/results/${cm}cm/release_175_rec.pkl $D/results/${name}_${cm}.mp4 --envs $envs --labels "$@" \
     --views far --no_robot --no_shell --cols 1 --w 480 --h 296 --far 0.62 35 -28 --frames 0 $((rel+160))
}
for cm in 10 15 25; do
  c=$(.venv_isaacsim/bin/python -c "
import json; g=json.load(open('$D/results/${cm}cm/meta.json'))['grid']; print(*[f\"{g[i]['stiffness']:.1e}\" for i in (1,2)], *[f\"{g[i]['damping']:.1e}\" for i in (2,)])"); set -- $c
  r $cm stiffness "0 1 2" "$cm cm  OLD  stiffness 1.0e-2" "$cm cm  NEW  S = 0.5  ($1)" "$cm cm  NEW  S = 1.5  ($2)"
  r $cm damping "3 2" "$cm cm  OLD  damping 6.0e-4" "$cm cm  NEW  zeta = 2  ($3)"
done
