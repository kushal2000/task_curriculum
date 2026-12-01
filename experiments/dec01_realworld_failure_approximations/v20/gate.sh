#!/bin/bash
# v20 gate: ONE startup of the full training pool -- the 9 curated groups (4500 locked designs, 500 shared sheets) with
# design_buckets [own, simple] (simple: emulated from each design), both modes at c 14 mm (fold_hold_check rounds).
cd /share/portal/kk837/task_curriculum_nov25
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games RC_PLATE_BOX=1
export TMPDIR=/tmp/${USER}_v20gate; mkdir -p $TMPDIR
/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.tasks.cloth.tests.fold_hold_check --headless \
  --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --c 0.014 --rounds_designs 0 1 \
  --out "outputs/v20/gate${TAG:-}_{design}_c{c}.csv" "env.fold_pool.variant_groups=[${GROUPS_OVERRIDE:-curated_s0_hinge_500_locked,curated_s1_outerflaps_500_locked,curated_s2_strip_500_locked,curated_s3_tpiece_500_locked,curated_s4_crosscut_500_locked,curated_s5_diagend_500_locked,curated_s6_corners_500_locked,curated_s7_twotees_500_locked,curated_s8_cutstrips_500_locked}]" env.fold_pool.num_geometries=${NGEOM:-4500} env.scene.num_envs=6144 \
  "env.fold_pool.goal_task.design_buckets=[own,simple]" env.fold_pool.goal_task.hold_limit_table=${TABLE:-null} "$@"
