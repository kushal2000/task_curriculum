#!/bin/bash
# v20c (2026-12-01): finetune v18b on the EXPRESSIVE sheet -- usheet4 (4 x 4 cells x 2 triangles, every edge a crease,
# loop creases as SOFT seams) on the 1000 training sheets. Per reset: own (every crease free, cloth-like), simple
# (welded to box2) or partial (each off-centre crease welded with p 0.5: random coarse pieces); a per-crease stiffness
# field; contact DR reaching the grippy regime where a dragging palm bunches the sheet (the real rw1 failure,
# outputs/realworld_repro/compare_rw1_real_vs_rigid_vs_expressive.mp4). v18's reward and goals unchanged.
cd /share/portal/kk837/task_curriculum_nov25; L=outputs/v20c/launch.log; H=isaacsimenvs/tasks/cloth/config/hold_limits
P=cloth_curated_v20
B=$PWD/outputs/material_finetune/2026-11-29_v18_2flaps/0_v18_2flaps/nn/snap_0_v18_2flaps_ep_4200.pth
[ -s $H/usheet4_1000.csv ] || { echo "no hold table -- stop" >> $L; exit 1; }
OV=("env.fold_pool.shapes=[usheet4-top-both]" env.fold_pool.num_geometries=1000
    "env.fold_pool.goal_task.design_buckets=[own,simple,partial]" env.fold_pool.goal_task.partial_lock_prob=0.5
    env.fold_pool.goal_task.hold_limit_table=$H/usheet4_1000.csv
    "env.fold_pool.goal_task.fold_c_edges=[0.008,0.012,0.02,0.032]" "env.fold_pool.goal_task.fold_w_edges=[0.06,0.15,0.4,1.5]"
    env.fold_pool.goal_task.move_yaw_buckets=true env.fold_pool.goal_task.sgs_group_by_geometry=false
    env.fold_pool.goal_task.sgs_min_fold_share=0.35
    env.reward.distance_delta_rew_scale=0.0 env.termination.ordered_tolerance=0.02
    env.physx_chain.slat_max_depenetration_velocity=0.3 env.rigid_cloth.soft_seam_stiffness=2000.0 env.rigid_cloth.soft_seam_damping=45.0
    env.rigid_cloth.hinge_flap_scale_per_joint=true
    "env.rigid_cloth.hinge_centre_stiffness_scale_range=[0.7,1.4]" "env.rigid_cloth.hinge_centre_damping_scale_range=[0.7,1.4]"
    "env.rigid_cloth.hinge_flap_stiffness_scale_range=[0.3,3.0]" "env.rigid_cloth.hinge_flap_damping_scale_range=[0.3,3.0]"
    "env.domain_randomization.cloth.slat_friction_scale=[0.8,1.8]" "env.domain_randomization.cloth.table_friction_scale=[0.6,2.0]"
    ${EXTRA_OV:-})
[ -n "${DRY:-}" ] && { printf '%s\n' "${OV[@]}"; exit 0; }
j=$(NAME=0_v20c_expressive_sheet BASE=$B LOAD_MODE=weights WANDB_PROJECT=$P VIEWER=1 VIEWER_EVERY=100 sbatch --parsable -J v20c_expressive_sheet \
    ${EXCLUDE:+--exclude=$EXCLUDE} experiments/nov27_material_finetune/train_4gpu.sbatch "${OV[@]}")
echo "launched v20c_expressive_sheet job $j (base $B, project $P) $(date +%H:%M)" >> $L
