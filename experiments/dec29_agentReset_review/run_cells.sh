#!/bin/bash
cd "$(dirname "$0")" && MUJOCO_GL=egl ../../.venv_isaaclab3/bin/python render_cell.py "$@"
