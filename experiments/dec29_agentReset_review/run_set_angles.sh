#!/bin/bash
# start_poses.py --set_angles, then its 24 pictures: the camera of the first set, and the same angle closer (home / on the way; lifted closer still)
set -euo pipefail
cd "$(dirname "$0")"
./run_start_poses.sh --set_angles
export SRC=results/start_poses_set MUJOCO_GL=egl; P=../../.venv_isaaclab3/bin/python
$P render_starts.py images/strips_24_set 122 -25 .62
LOOK=0,0,.66 $P render_starts.py images/strips_24_set_close 122 -25 .47 {t2b,b2t,l2r,r2l}_{1,2,3}
LOOK=0,0,.57 $P render_starts.py images/strips_24_set_close 122 -25 .34 {t2b,b2t,l2r,r2l}_{4,5,6}
