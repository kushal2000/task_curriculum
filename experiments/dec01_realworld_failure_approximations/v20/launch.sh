#!/bin/bash
# v20 (2026-12-01): finetune v18b (v18 random flaps, ep4200) on the CURATED design set -- 9 subproblems x 500 locked
# designs (outputs/realworld_repro: why), 4500 geometries on 500 shared sheets, each design also emulating the simple
# hinge (design_buckets [own, simple]); materials binned toward light / soft cloth. v18's reward and goals unchanged.
#   v20a_curated_uniform       mild per-env hinge DR (centre / flap stiffness + damping x[0.7, 1.4])
#   v20b_curated_differential  the collaborator's differential DR: non-centre damping x[0.001, 0.1], centre x[1, 10];
#                              non-centre stiffness x[0.1, 1], centre x[1, 3]; each flap crease its own draw
cd /share/portal/kk837/task_curriculum_nov25; L=outputs/v20/launch.log; H=isaacsimenvs/tasks/cloth/config/hold_limits
P=cloth_curated_v20
B=$PWD/outputs/material_finetune/2026-11-29_v18_2flaps/0_v18_2flaps/nn/snap_0_v18_2flaps_ep_4200.pth
SUBS=${SUBS:-"s0_hinge s1_outerflaps s2_strip s3_tpiece s4_crosscut s5_diagend s6_corners s7_twotees s8_cutstrips"}
G=$(for s in $SUBS; do printf "curated_${s}_500_locked,"; done | sed 's/,$//'); NG=$(( $(echo $SUBS | wc -w) * 500 ))
[ -s $H/curated_4500_locked.csv ] || { echo "no hold table -- stop" >> $L; exit 1; }
[ -s $B ] || { echo "no base checkpoint $B -- stop" >> $L; exit 1; }
COMMON=("env.fold_pool.variant_groups=[$G]" env.fold_pool.num_geometries=$NG
        "env.fold_pool.goal_task.design_buckets=[own,simple]" env.fold_pool.goal_task.hold_limit_table=$H/curated_4500_locked.csv
        "env.fold_pool.goal_task.fold_c_edges=[0.008,0.012,0.02,0.032]" "env.fold_pool.goal_task.fold_w_edges=[0.06,0.15,0.4,1.5]"
        env.fold_pool.goal_task.move_yaw_buckets=true env.fold_pool.goal_task.sgs_group_by_geometry=false
        env.fold_pool.goal_task.sgs_min_fold_share=0.35
        env.reward.distance_delta_rew_scale=0.0 env.termination.ordered_tolerance=0.02)
UNIF=("env.rigid_cloth.hinge_centre_stiffness_scale_range=[0.7,1.4]" "env.rigid_cloth.hinge_flap_stiffness_scale_range=[0.7,1.4]"
      "env.rigid_cloth.hinge_centre_damping_scale_range=[0.7,1.4]" "env.rigid_cloth.hinge_flap_damping_scale_range=[0.7,1.4]")
DIFF=(env.rigid_cloth.hinge_flap_scale_per_joint=true
      "env.rigid_cloth.hinge_centre_stiffness_scale_range=[1.0,3.0]" "env.rigid_cloth.hinge_flap_stiffness_scale_range=[0.1,1.0]"
      "env.rigid_cloth.hinge_centre_damping_scale_range=[1.0,10.0]" "env.rigid_cloth.hinge_flap_damping_scale_range=[0.001,0.1]")
launch() {
  local R=$1; shift
  local j=$(NAME=0_$R BASE=$B LOAD_MODE=weights WANDB_PROJECT=$P VIEWER=1 VIEWER_EVERY=100 sbatch --parsable -J $R ${EXCLUDE:+--exclude=$EXCLUDE} \
            experiments/nov27_material_finetune/train_4gpu.sbatch "${COMMON[@]}" "$@")
  echo "launched $R job $j (base $B, project $P) $(date +%H:%M)" >> $L
}
[ -n "${DRY:-}" ] && { echo "COMMON ${COMMON[*]}"; echo "UNIF ${UNIF[*]}"; echo "DIFF ${DIFF[*]}"; exit 0; }
[ "${ONLY:-a}" != b ] && [ "${ONLY:-}" != none ] && launch v20a_curated_uniform "${UNIF[@]}"
[ "${ONLY:-b}" != a ] && [ "${ONLY:-}" != none ] && launch v20b_curated_differential "${DIFF[@]}"
