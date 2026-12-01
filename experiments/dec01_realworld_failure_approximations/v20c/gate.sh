#!/bin/bash
# v20c gate: one startup of the training pool (usheet4 on 1000 sheets, 6144 envs, soft seams, the hold table) with
# design_buckets [own, simple, partial] -- each mode one hold round at c 14 mm (partial: random welds per reset).
cd /share/portal/kk837/task_curriculum_nov25
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games RC_PLATE_BOX=1
export TMPDIR=/tmp/${USER}_v20cgate; mkdir -p $TMPDIR
/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.tasks.cloth.tests.fold_hold_check --headless \
  --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --c 0.014 --rounds_designs 0 1 2 \
  --out "outputs/v20c/gate_{design}_c{c}.csv" "env.fold_pool.shapes=[usheet4-top-both]" env.fold_pool.num_geometries=1000 env.scene.num_envs=6144 \
  "env.fold_pool.goal_task.design_buckets=[own,simple,partial]" env.fold_pool.goal_task.partial_lock_prob=0.5 \
  env.fold_pool.goal_task.hold_limit_table=isaacsimenvs/tasks/cloth/config/hold_limits/usheet4_1000.csv \
  "env.fold_pool.goal_task.fold_c_edges=[0.008,0.012,0.02,0.032]" "env.fold_pool.goal_task.fold_w_edges=[0.06,0.15,0.4,1.5]" \
  env.physx_chain.slat_max_depenetration_velocity=0.3 env.rigid_cloth.soft_seam_stiffness=2000.0 env.rigid_cloth.soft_seam_damping=45.0 \
  env.rigid_cloth.hinge_flap_scale_per_joint=true "env.rigid_cloth.hinge_centre_stiffness_scale_range=[0.7,1.4]" \
  "env.rigid_cloth.hinge_centre_damping_scale_range=[0.7,1.4]" "env.rigid_cloth.hinge_flap_stiffness_scale_range=[0.3,3.0]" \
  "env.rigid_cloth.hinge_flap_damping_scale_range=[0.3,3.0]" "env.domain_randomization.cloth.slat_friction_scale=[0.8,1.8]" \
  "env.domain_randomization.cloth.table_friction_scale=[0.6,2.0]"
