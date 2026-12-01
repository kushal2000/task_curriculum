#!/bin/bash
# Renders of v18 random flaps ep4200 on its own design family (2 random flaps, locked sheet 7), pinned 90 deg, fold in
# place, sampled actions, 2 episodes each -- a ladder from the eval setting (10 cm) up to rw1's 23 x 23 cm denim
# (0.19 kg/m^2, 1 mm), to see where it stops folding. Training DR otherwise (bending length c: per-cell overrides).
cd /share/portal/kk837/task_curriculum_nov25; L=outputs/realworld_repro/render_limits.log
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games PINNED_YAW_DEG=90 RC_PLATE_BOX=1
PY=/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python; D=outputs/realworld_repro/render_limits; mkdir -p $D
CK=$PWD/outputs/material_finetune/2026-11-29_v18_2flaps/0_v18_2flaps/nn/snap_0_v18_2flaps_ep_4200.pth
DS=2flaps_any_1000_locked_0007-top-both
BASEOV="env.fold_pool.goal_task.hold_limit_table=null env.fold_pool.goal_task.random_fold_only=true env.fold_pool.goal_task.fold_yaw_edges_deg=[-90.5,-89.5] env.fold_pool.init_fold_prob=0.0 env.reward.distance_delta_rew_scale=0.0"
ORD="env.termination.success=ordered_sym env.termination.ordered_tolerance=0.02 env.termination.success_steps=10"
MAT="env.fold_pool.goal_task.fold_w_edges=[0.19,0.1901] env.fold_pool.goal_task.fold_tau_edges=[0.2,0.3] env.fold_pool.goal_task.fold_c_edges=[0.02,0.0202] env.fold_pool.thickness_range=[0.001,0.001]"
# name | sheet side [m] | extra | label
CON=("s10_default|0.10||10 cm, training material DR"
     "s10_denim|0.10|$MAT|10 cm, denim material (0.19 kg/m2, c 20 mm, 1 mm)"
     "s15_denim|0.15|$MAT|15 cm, denim material"
     "s20_denim|0.20|$MAT|20 cm, denim material"
     "s23_denim|0.23|$MAT|23 cm = rw1 denim")
jobs_=()
for c in "${CON[@]}"; do IFS='|' read C S EX LAB <<< "$c"
  [ -n "${SEL:-}" ] && [[ " $SEL " != *" $C "* ]] && continue
  jobs_+=("export TMPDIR=/tmp/\${USER}_rlim_$C; mkdir -p \$TMPDIR; $PY experiments/nov27_controlled_evals/render_rigid_cloth.py --headless --enable_cameras --checkpoint $CK --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --episodes 2 --seed 1 --label 'v18 random flaps ep4200 · 2 random flaps · $LAB · 90 deg' --out $D/$C 'env.fold_pool.shapes=[$DS]' env.fold_pool.length_range=[$S,$S] env.fold_pool.width_range=[$S,$S] $BASEOV $ORD $EX > $D/$C.log 2>&1 && LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 .venv/isaaclab3/bin/python experiments/nov27_controlled_evals/render_recording.py $D/$C >> $D/$C.log 2>&1")
done
echo "start $(date +%H:%M): ${#jobs_[@]} renders" >> $L
printf '%s\0' "${jobs_[@]}" | xargs -0 -P ${PAR:-2} -I{} bash -c '{}; echo "rc=$? $(date +%H:%M) :: $(echo "{}" | grep -oE "\-\-out [^ ]+")" >> '"$L"
echo "DONE $(date +%H:%M)" >> $L
