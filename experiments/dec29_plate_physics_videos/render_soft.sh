#!/bin/bash
# 25 cm box2 from 175 deg: Kushal's softest and stiffest allowed hinge (0.3 kg/m^2), ours at S 0.5 and 1.5 (3 kg/m^2).
set -euo pipefail
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl
D=experiments/dec29_plate_physics_videos
sed 's/"--envs", "0"/"--envs", sys.argv[5]/' $D/render_folded.py > $D/render_folded_env.py
sed -i 's/, out, "--envs", sys.argv\[5\]/, out, "--envs", ENV/; s/^src, phase, out, label = .*/src, phase, out, label, ENV = Path(sys.argv[1]), *sys.argv[2:6]/' $D/render_folded_env.py
R=$D/results
.venv_isaaclab3/bin/python $D/render_folded_env.py $R/kushal_release_25cm release_175 $R/soft_kushal_low.mp4 "" 3
.venv_isaaclab3/bin/python $D/render_folded_env.py $R/kushal_release_25cm release_175 $R/soft_kushal_high.mp4 "" 0
.venv_isaaclab3/bin/python $D/render_folded_env.py $R/25cm release_175 $R/soft_ours_low.mp4 "" 1
.venv_isaaclab3/bin/python $D/render_folded_env.py $R/25cm release_175 $R/soft_ours_high.mp4 "" 2
