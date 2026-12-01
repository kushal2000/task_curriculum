#!/bin/bash
# Mesh stability sweep: v18 random flaps ep4200 on nmesh2-top-both (seams joined), 100 envs, the reproduction's
# protocol, EVAL_STABILITY=1 (peak grid-point speed, steps > 1.5 m/s). One PhysX knob at a time, then all together.
cd /share/portal/kk837/task_curriculum_nov25; L=outputs/realworld_repro/stability.log
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games PINNED_YAW_DEG=90 RC_PLATE_BOX=1 EVAL_STABILITY=1
PY=/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python; O=outputs/realworld_repro/stability; mkdir -p $O
CK=$PWD/outputs/material_finetune/2026-11-29_v18_2flaps/0_v18_2flaps/nn/snap_0_v18_2flaps_ep_4200.pth
BASEOV="env.fold_pool.goal_task.hold_limit_table=null env.fold_pool.goal_task.random_fold_only=true env.fold_pool.goal_task.fold_yaw_edges_deg=[-90.5,-89.5] env.fold_pool.length_range=[0.10,0.10] env.fold_pool.init_fold_prob=0.0 env.reward.distance_delta_rew_scale=0.0"
SURF="env.termination.success=surface env.termination.success_steps=10 env.termination.surface.ref_step=12 env.termination.surface.tolerance_frac=0.1 env.termination.surface.layered=true env.termination.surface.goal=analytic env.termination.max_in_place_dist=1.0e9"
DEP="env.physx_chain.slat_max_depenetration_velocity=0.3"; IT="env.physx_chain.solver_position_iterations=16 env.physx_chain.solver_velocity_iterations=2"; AR="env.physx_chain.hinge_armature=0.01"
CON=("box2_base|box2-top-both|" "mesh_base|nmesh2-top-both|" "mesh_depen0.3|nmesh2-top-both|$DEP" "mesh_iters16v2|nmesh2-top-both|$IT"
     "mesh_armature0.01|nmesh2-top-both|$AR" "mesh_all|nmesh2-top-both|$DEP $IT $AR")
jobs_=()
for c in "${CON[@]}"; do IFS='|' read C DS EX <<< "$c"
  jobs_+=("export TMPDIR=/tmp/\${USER}_stab_$C; mkdir -p \$TMPDIR; $PY -m isaacsimenvs.scripts.evaluation.eval --task Isaacsimenvs-RigidCloth-Direct-v0 --checkpoint $CK --policy_config pretrained_policy/config.yaml --sapg_expl_coef 0 --max_steps 400 --success_tolerance 0.01 --num_assets_per_type 1 --single_variant --stochastic --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --num_envs 100 --seed 1 --out $O/${C}__n100__s1.json 'env.fold_pool.shapes=[$DS]' $BASEOV $SURF $EX > $O/$C.log 2>&1")
done
echo "start $(date +%H:%M): ${#jobs_[@]} jobs" >> $L
printf '%s\0' "${jobs_[@]}" | xargs -0 -P 3 -I{} bash -c '{}; echo "rc=$? $(date +%H:%M) :: $(echo "{}" | grep -oE "\-\-out [^ ]+")" >> '"$L"
echo "DONE $(date +%H:%M)" >> $L
