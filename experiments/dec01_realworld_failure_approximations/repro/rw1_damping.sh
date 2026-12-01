#!/bin/bash
# rw1 replica (23 x 23 cm, 0.19 kg/m^2, 1 mm, c 20 mm, pinned 90 deg) with plate linear + angular damping (crude air
# drag; terminal velocity g / d: d 3 -> 3.3 m/s, 6 -> 1.6 m/s, 12 -> 0.8 m/s). Does it make the flip harder / rw1-like?
cd /share/portal/kk837/task_curriculum_nov25; L=outputs/realworld_repro/rw1_damping.log
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games PINNED_YAW_DEG=90 RC_PLATE_BOX=1 EVAL_SIGNATURE=1 EVAL_STABILITY=1 STAB_POP_MPS=5.0
PY=/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python; O=outputs/realworld_repro/rw1_damping; mkdir -p $O
CK=$PWD/outputs/material_finetune/2026-11-29_v18_2flaps/0_v18_2flaps/nn/snap_0_v18_2flaps_ep_4200.pth
GEO="env.fold_pool.length_range=[0.23,0.23] env.fold_pool.width_range=[0.23,0.23] env.fold_pool.thickness_range=[0.001,0.001]"
MAT="env.fold_pool.goal_task.fold_w_edges=[0.19,0.1901] env.fold_pool.goal_task.fold_tau_edges=[0.2,0.3] env.fold_pool.goal_task.fold_c_edges=[0.02,0.0202]"
BASEOV="env.fold_pool.goal_task.hold_limit_table=null env.fold_pool.goal_task.random_fold_only=true env.fold_pool.goal_task.fold_yaw_edges_deg=[-90.5,-89.5] env.fold_pool.init_fold_prob=0.0 env.reward.distance_delta_rew_scale=0.0"
SURF="env.termination.success=surface env.termination.success_steps=10 env.termination.surface.ref_step=12 env.termination.surface.tolerance_frac=0.1 env.termination.surface.layered=true env.termination.surface.goal=analytic env.termination.max_in_place_dist=1.0e9"
jobs_=()
# ONE startup per damping value (a USD attribute), the three designs in it (150 envs: 50 each, split by design after)
for k in ${DAMPS:-0 3 6 12}; do C="3designs_damp${k}"
  DAMP=$([ $k = 0 ] && echo "" || echo "env.rigid_cloth.plate_linear_damping=$k.0 env.rigid_cloth.plate_angular_damping=$k.0")
  jobs_+=("export TMPDIR=/tmp/\${USER}_rw1d_$C; mkdir -p \$TMPDIR; $PY -m isaacsimenvs.scripts.evaluation.eval --task Isaacsimenvs-RigidCloth-Direct-v0 --checkpoint $CK --policy_config pretrained_policy/config.yaml --sapg_expl_coef 0 --max_steps 400 --success_tolerance 0.01 --num_assets_per_type 1 --single_variant --stochastic --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --num_envs 150 --seed 1 --out $O/${C}__n150__s1.json 'env.fold_pool.shapes=[box2-top-both,2flaps_any_1000_locked_0007-top-both,2strips_any_1000_locked_0007-top-both]' env.fold_pool.num_geometries=3 $GEO $MAT $BASEOV $SURF $DAMP > $O/$C.log 2>&1")
done
echo "start $(date +%H:%M): ${#jobs_[@]} jobs" >> $L
printf '%s\0' "${jobs_[@]}" | xargs -0 -P 4 -I{} bash -c '{}; echo "rc=$? $(date +%H:%M) :: $(echo "{}" | grep -oE "\-\-out [^ ]+")" >> '"$L"
echo "DONE $(date +%H:%M)" >> $L
