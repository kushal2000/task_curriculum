#!/bin/bash
# One rank of a dec21_progress_goal training (an array of 4, submitted by launch.sh). RUN: tilt30 | upright | angle_tilt30 | angle_tilt30_from_dec19.
# dec20_pc_6families' recipe on box2 + split, from the Play prior; only the fold progress reward differs
# (angle_tilt30: also the off-table limit, 10 cm from the start).
# HW=pro6000: one RTX PRO 6000 with all 24576 envs (1 node, about 2 x slower per epoch) instead of 4 ranks x 6144.
# SMOKE=1: 10 epochs at 1536 envs per rank, no wandb.
set -euo pipefail
cd "$(dirname "$0")/../.."
PRIOR=outputs/intersect_start/rlDagger/play_pc_real_rl_from_dagger_ep55000_fp16.pth FREEZE=50 FAMILIES=[box2,split]
ANGLE=(env.reward.fold_progress=angle env.reward.progress_max_tilt_deg=30.0
       "env.termination.off_table_curriculum.overhang=[0.10,0.05,0.03,0.01,0.0]")
case "${RUN:?RUN=...}" in
    tilt30)  NAME=pc_box2split_progress_follow_tilt30; GOAL=(env.reward.progress_goal=follow env.reward.progress_max_tilt_deg=30.0) ;;
    upright) NAME=pc_box2split_progress_follow_upright; GOAL=(env.reward.progress_goal=follow_upright) ;;
    angle_tilt30) NAME=pc_box2split_angle_tilt30_offtable10cm; GOAL=("${ANGLE[@]}") ;;
    # warm start: dec19's box2split at its last epoch (actor, critic, normalisers); the reward changes, so the critic warms up first
    angle_tilt30_from_dec19) NAME=pc_box2split_angle_tilt30_offtable10cm_from_dec19; GOAL=("${ANGLE[@]}")
        PRIOR=outputs/2026-12-19/18-20-51/0_pc_6families_staged_box2split/nn/last_0_pc_6families_staged_box2split_ep_3000_rew_308.1726.pth ;;
    # only goals whose fold travels within 60 deg of 230 deg in the env frame, where dec19's policy folds (README, probe_attempts)
    angle_tilt30_sector120_from_dec19) NAME=pc_box2split_angle_tilt30_sector120_from_dec19
        GOAL=("${ANGLE[@]}" env.fold_pool.goal_task.sector_deg=120.0 env.fold_pool.goal_task.sector_centre_deg=230.0)
        PRIOR=outputs/2026-12-19/18-20-51/0_pc_6families_staged_box2split/nn/last_0_pc_6families_staged_box2split_ep_3000_rew_308.1726.pth ;;
    # each split piece paid on its own, 10 cm off the table allowed at every stage, 2/3 split sheets, the gate advances at 40 %
    sector120_meanpieces) NAME=pc_box2split_angle_meanpieces_sector120_from_r3
        GOAL=("${ANGLE[@]:0:2}" env.reward.angle_pieces=mean "env.termination.off_table_curriculum.overhang=[0.10]"
              "env.fold_pool.family_weights=[1.0,2.0]" env.termination.gate_curriculum.advance_rate=0.4
              env.fold_pool.goal_task.sector_deg=120.0 env.fold_pool.goal_task.sector_centre_deg=230.0)
        PRIOR=${START:-outputs/probe_attempts/round3_last.pth} ;;
    # the same without box2, every other setting equal: can split's pieces all be learned when nothing competes?
    sector120_split_only) NAME=pc_split_angle_meanpieces_sector120_from_r4; FAMILIES=[split]
        GOAL=("${ANGLE[@]:0:2}" env.reward.angle_pieces=mean "env.termination.off_table_curriculum.overhang=[0.10]"
              env.termination.gate_curriculum.advance_rate=0.4
              env.fold_pool.goal_task.sector_deg=120.0 env.fold_pool.goal_task.sector_centre_deg=230.0)
        PRIOR=${START:-outputs/probe_attempts/round4_ep800.pth} ;;
    # sector120_meanpieces with the goals widened to 230 +- 90 deg
    sector180_meanpieces) NAME=pc_box2split_angle_meanpieces_sector180_from_r4
        GOAL=("${ANGLE[@]:0:2}" env.reward.angle_pieces=mean "env.termination.off_table_curriculum.overhang=[0.10]"
              "env.fold_pool.family_weights=[1.0,2.0]" env.termination.gate_curriculum.advance_rate=0.4
              env.fold_pool.goal_task.sector_deg=180.0 env.fold_pool.goal_task.sector_centre_deg=230.0)
        PRIOR=${START:-outputs/probe_attempts/round4_ep1700.pth} ;;
    # box2 back beside the split-only policy (1 : 5), goals within 230 +- 90 deg
    sector180_box2back) NAME=pc_box2split_angle_meanpieces_sector180_from_r5
        GOAL=("${ANGLE[@]:0:2}" env.reward.angle_pieces=mean "env.termination.off_table_curriculum.overhang=[0.10]"
              "env.fold_pool.family_weights=[1.0,5.0]" env.termination.gate_curriculum.advance_rate=0.4
              env.fold_pool.goal_task.sector_deg=180.0 env.fold_pool.goal_task.sector_centre_deg=230.0)
        PRIOR=${START:-outputs/probe_attempts/round5_ep900.pth} ;;
    # directions first: goals within 230 +- 120 deg, the gate held at its second stage (9 cm)
    sector240_gate9) NAME=pc_box2split_angle_meanpieces_sector240_gate9_from_r7
        GOAL=("${ANGLE[@]:0:2}" env.reward.angle_pieces=mean "env.termination.off_table_curriculum.overhang=[0.10]"
              "env.fold_pool.family_weights=[1.0,2.0]" env.termination.gate_curriculum.start_stage=1 env.termination.gate_curriculum.advance_rate=2.0
              env.fold_pool.goal_task.sector_deg=240.0 env.fold_pool.goal_task.sector_centre_deg=230.0)
        PRIOR=${START:-outputs/probe_attempts/round7_ep200.pth} ;;
    # the next step out: 230 +- 150 deg. Launched on both kinds of hardware: one GPU against 4 averaged ranks, all else equal
    sector300_gate9) NAME=pc_box2split_angle_meanpieces_sector300_gate9_from_r8_$([ "${HW:-mn}" = pro6000 ] && echo 1gpu || echo 4gpu)
        GOAL=("${ANGLE[@]:0:2}" env.reward.angle_pieces=mean "env.termination.off_table_curriculum.overhang=[0.10]"
              "env.fold_pool.family_weights=[1.0,2.0]" env.termination.gate_curriculum.start_stage=1 env.termination.gate_curriculum.advance_rate=2.0
              env.fold_pool.goal_task.sector_deg=300.0 env.fold_pool.goal_task.sector_centre_deg=230.0)
        PRIOR=${START:-outputs/probe_attempts/round8_ep700.pth} ;;
    *) echo "[run] unknown RUN=$RUN" >&2; exit 2 ;;
esac
ENVS=6144 BLOCK=1024 EPOCHS=${EPOCHS:-3000}
WANDB_ARGS=(--wandb_activate --wandb_project task_curriculum --wandb_group dec21_progress_goal --wandb_name "$NAME"
            --wandb_tags pcrl "tag:$NAME" --wandb_entity "" --capture_viewer)
if [ "${SMOKE:-0}" = 1 ]; then ENVS=1536 BLOCK=256 EPOCHS=10 NAME=${NAME}_smoke WANDB_ARGS=(); fi
WINDOW=12500 TRAIN=cluster/multinode_train.sh
if [ "${HW:-mn}" = pro6000 ]; then
    ENVS=$((4 * ENVS)) BLOCK=$((4 * BLOCK)) WINDOW=50000 TRAIN=experiments/train.sh
    export WANDB=0 VIEWER=0 SMOKE=0             # train.sh: its PhysX start retries; the arguments below carry our wandb
else
    export PC_PARAM_AVERAGE=1
fi
exec "$TRAIN" --task Isaacsimenvs-RigidCloth-Direct-v0 \
    --experiment experiments/dec20_pc_6families/pc_6families.yaml \
    --checkpoint "$PRIOR" \
    --checkpoint_load_mode weights --pc_actor_freeze_epochs "$FREEZE" --shape_stats_every 25 "${WANDB_ARGS[@]}" \
    "env.fold_pool.families=$FAMILIES" "${GOAL[@]}" agent.params.seed=1 "agent.params.config.name=0_$NAME" \
    env.scene.num_envs=$ENVS agent.params.config.minibatch_size=$ENVS \
    agent.params.config.central_value_config.minibatch_size=$ENVS agent.params.config.expl_coef_block_size=$BLOCK \
    agent.params.config.max_epochs=$EPOCHS \
    env.termination.gate_curriculum.window_episodes=$WINDOW env.termination.off_table_curriculum.window_episodes=$WINDOW
