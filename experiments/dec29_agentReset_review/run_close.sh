#!/bin/bash
# home and on-the-way pictures of results/start_poses_set, closer than the first set and moved so that no hand is cut off
cd "$(dirname "$0")"
SRC=results/start_poses_set LOOK=.025,.016,.66 MUJOCO_GL=egl ../../.venv_isaaclab3/bin/python render_starts.py images/strips_24_set_close 122 -25 .52 {t2b,b2t,l2r,r2l}_{1,2,3}
