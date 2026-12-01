#!/bin/bash
# rw2 replica renders (towel 25 x 12.5 cm, 0.8 kg/m^2 = 25 g, pinned 90 deg), v18 random flaps ep4200, 2 episodes each.
cd /share/portal/kk837/task_curriculum_nov25; L=outputs/realworld_repro/render_rw2.log
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games PINNED_YAW_DEG=90 RC_PLATE_BOX=1
PY=/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python; D=outputs/realworld_repro/render_rw2; mkdir -p $D
CK=$PWD/outputs/material_finetune/2026-11-29_v18_2flaps/0_v18_2flaps/nn/snap_0_v18_2flaps_ep_4200.pth
BASEOV="env.fold_pool.goal_task.hold_limit_table=null env.fold_pool.goal_task.random_fold_only=true env.fold_pool.goal_task.fold_yaw_edges_deg=[-90.5,-89.5] env.fold_pool.init_fold_prob=0.0 env.reward.distance_delta_rew_scale=0.0"
ORD="env.termination.success=ordered_sym env.termination.ordered_tolerance=0.02 env.termination.success_steps=10"
GEO="env.fold_pool.length_range=[0.25,0.25] env.fold_pool.width_range=[0.125,0.125] env.fold_pool.goal_task.fold_w_edges=[0.8,0.801] env.fold_pool.goal_task.fold_tau_edges=[0.2,0.3]"
CON=("vertical_slab3_c20|2strips_any_1000_locked_0007-top-both|0.003|0.02||vertical flaps, 3 mm, c 20 mm (drags)"
     "mesh_slab6_c20|nmesh2-top-both|0.006|0.02|env.physx_chain.slat_max_depenetration_velocity=0.3|16-triangle mesh, 6 mm, c 20 mm (does not move?)"
     "randomflaps_slab6_c20|2flaps_any_1000_locked_0007-top-both|0.006|0.02||random flaps, 6 mm, c 20 mm (folds)")
jobs_=()
for c in "${CON[@]}"; do IFS='|' read C DS T CC EX LAB <<< "$c"
  jobs_+=("export TMPDIR=/tmp/\${USER}_rrw2_$C; mkdir -p \$TMPDIR; $PY experiments/nov27_controlled_evals/render_rigid_cloth.py --headless --enable_cameras --checkpoint $CK --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --episodes 2 --seed 1 --label 'v18 random flaps · rw2 towel 25x12.5 cm 25 g · $LAB' --out $D/$C 'env.fold_pool.shapes=[$DS]' $GEO env.fold_pool.thickness_range=[$T,$T] env.fold_pool.goal_task.fold_c_edges=[$CC,0.0202] $BASEOV $ORD $EX > $D/$C.log 2>&1 && LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 .venv/isaaclab3/bin/python experiments/nov27_controlled_evals/render_recording.py $D/$C >> $D/$C.log 2>&1")
done
echo "start $(date +%H:%M)" >> $L
printf '%s\0' "${jobs_[@]}" | xargs -0 -P 3 -I{} bash -c '{}; echo "rc=$? $(date +%H:%M) :: $(echo "{}" | grep -oE "\-\-out [^ ]+")" >> '"$L"
echo "DONE $(date +%H:%M)" >> $L
