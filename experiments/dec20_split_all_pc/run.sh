#!/bin/bash
# One node's part of the 4-node split_all_pc training (an array task submitted by launch.sh). From the Play
# point-cloud prior: actor only, frozen 50 epochs while the critic warms up.
# SMOKE=1: 1536 envs per rank, 10 epochs, the name with _smoke, no wandb.
set -euo pipefail
cd "$(dirname "$0")/../.."
PRIOR=outputs/intersect_start/rlDagger/play_pc_real_rl_from_dagger_ep55000_fp16.pth   # with our student_env.json
NAME=pc_split_d0to4_fullfold_hold3f_ungated
if [ "${SMOKE:-0}" = 1 ]; then
    NAME=${NAME}_smoke
    EXTRA=(env.scene.num_envs=1536 agent.params.config.max_epochs=10 agent.params.config.minibatch_size=1536
           agent.params.config.central_value_config.minibatch_size=1536 agent.params.config.expl_coef_block_size=256)
else
    EXTRA=(--wandb_activate --wandb_project task_curriculum --wandb_group dec20_split_all_pc --wandb_name "$NAME"
           --wandb_tags pcrl multinode "tag:$NAME" --wandb_entity "" --capture_viewer)
fi

export PC_PARAM_AVERAGE=1
# The local folder is 0_<name>: SAPG reads the leading number as the policy index; wandb gets <name>.
exec cluster/multinode_train.sh --task Isaacsimenvs-RigidCloth-Direct-v0 \
    --experiment experiments/dec20_split_all_pc/split_all_pc.yaml \
    --checkpoint "$PRIOR" --checkpoint_load_mode weights --pc_actor_freeze_epochs 50 \
    --shape_stats_every 25 "${EXTRA[@]}" agent.params.seed=1 "agent.params.config.name=0_$NAME"
