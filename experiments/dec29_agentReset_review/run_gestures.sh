#!/bin/bash
# start_poses.py --gestures unless SKIP=1, then render_gestures.py "$@"
set -euo pipefail
cd "$(dirname "$0")"
[ "${SKIP:-0}" = 1 ] || ./run_start_poses.sh --gestures
MUJOCO_GL=egl ../../.venv_isaaclab3/bin/python render_gestures.py "$@"
