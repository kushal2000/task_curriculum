#!/bin/bash
# The edge-pinch test at the current physics and at 2x substeps, 192 envs each, two at a time on this node's GPU.
cd /share/portal/kk837/task_curriculum_nov25
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games RC_PLATE_BOX=1
O=outputs/physics_stability/pinch; PY=/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python
$PY experiments/dec03_physics_stability/pinch_test.py --headless --tag base --num_envs ${NENV:-192} > $O/base.log 2>&1 &
sleep 30
$PY experiments/dec03_physics_stability/pinch_test.py --headless --tag sub2 --num_envs ${NENV:-192} env.sim.dt=0.001041666667 env.decimation=16 > $O/sub2.log 2>&1 &
wait; echo "$(date +%H:%M) pinch sweep done"
