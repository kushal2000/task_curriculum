#!/bin/bash
# One rank of the 4-GPU continuation of a dec21 run (an array of 4 on gpu_5090, cluster/multinode_train.sh):
# 4 ranks x 6144 envs = the 24576 envs of the single-GPU run, about 2 x faster per epoch.
#
#   RUN=goal180_angle_s2 | goal180_angle_faredge_s1     which policy (its overrides and gate stage below)
#   FROM=<last_*.pth / periodic_*.pth>                  a FULL checkpoint (actor, central critic, normalisers);
#                                                       a snap_* is actor only and loses the fold in the first update
#   EPOCHS (default 6000 more), SMOKE=1 (80 epochs, no wandb)
#
#   cluster/submit.sh --partition=gpu_5090 --gres=gpu:1 --mem=80G --array=0-3 --job-name=px_train_mn --time=36:00:00 \
#       --no-requeue env RUN=goal180_angle_s2 FROM=<pth> experiments/dec21_angle_progress/continue_4gpu.sh
# Loaded as weights (a resume carries the 24576-env rollout state, which does not fit a rank): the optimizer starts
# fresh (so the adaptive learning rate starts at 1e-5, where the single-GPU run had settled: at the recipe's 1e-4 the
# first update moved the policy by KL 4.9) and the gate curriculum starts at STAGE.
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${RUN:?RUN=...}" in
    goal180_angle_s2)         EXTRA=() ;                                      STAGE=${STAGE:-2}; SEED=2 ;;
    goal180_angle_faredge_s1) EXTRA=(env.reward.approach_target=far_edge);    STAGE=${STAGE:-3}; SEED=1 ;;
    *) echo "[continue] unknown RUN=$RUN" >&2; exit 2 ;;
esac
NAME=split_d0d1_${RUN}_continue_4gpu EPOCHS=${EPOCHS:-6000}
WANDB_ARGS=(--wandb_activate --wandb_project task_curriculum --wandb_group dec21_angle_progress --wandb_name "$NAME"
            --wandb_tags "tag:$NAME" --wandb_entity "")
if [ "${SMOKE:-0}" = 1 ]; then EPOCHS=80 NAME=${NAME}_smoke WANDB_ARGS=(); fi
export PC_PARAM_AVERAGE=1   # local optimizer steps, the ranks averaged once per epoch (train.py)
exec cluster/multinode_train.sh --task Isaacsimenvs-RigidCloth-Direct-v0 \
    --experiment experiments/dec21_angle_progress/split_angle.yaml \
    --checkpoint "${FROM:?FROM=<full checkpoint>}" --checkpoint_load_mode weights "${WANDB_ARGS[@]}" \
    env.reward.fold_progress=angle "${EXTRA[@]}" agent.params.seed=$SEED "agent.params.config.name=0_pxpool_$NAME" \
    env.scene.num_envs=6144 agent.params.config.minibatch_size=6144 \
    agent.params.config.central_value_config.minibatch_size=6144 agent.params.config.expl_coef_block_size=1024 \
    agent.params.config.max_epochs=$EPOCHS agent.params.config.learning_rate=1e-5 \
    env.termination.gate_curriculum.start_stage=$STAGE env.termination.gate_curriculum.window_episodes=12500
