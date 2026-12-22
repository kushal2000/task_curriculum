#!/bin/bash
# One node's part of a 4-node pc_6families training (an array task submitted by launch.sh). STAGE picks the run:
#
#   STAGE          run name (local folder: 0_<name>)   pool                       starts from
#   joint          pc_6families_joint                  all six                    the Play prior
#   box2split      pc_6families_staged_box2split       box2, split                the Play prior
#   stripflaps     pc_6families_staged_stripflaps      + strips, corner_flaps     box2split's last checkpoint
#   centerPrecise  pc_6families_staged_centerPrecise   + center_precise_vert/diag the stripflaps run's last checkpoint
#
# From the Play prior: actor only, frozen 50 epochs while the critic warms up. From a stage: its whole last_*
# checkpoint (actor, critic, normalisers), weights only: the epoch, the optimizer and both curricula start
# again from 0. box2split and stripflaps stop early once every family of theirs folds at >= 60% over 200 epochs.
# SMOKE=1: 1536 envs per rank, 10 epochs, names with _smoke, no wandb.
set -euo pipefail
cd "$(dirname "$0")/../.."
PRIOR=outputs/intersect_start/rlDagger/play_pc_real_rl_from_dagger_ep55000_fp16.pth   # with our student_env.json
SIX=[box2,split,corner_flaps,strips,center_precise_vert,center_precise_diag]
SUFFIX=""; [ "${SMOKE:-0}" = 1 ] && SUFFIX=_smoke

case "${STAGE:?STAGE=joint|box2split|stripflaps|centerPrecise}" in
    joint)         NAME=pc_6families_joint;                FAMILIES=$SIX;                        FROM=""; STOP=0 ;;
    box2split)     NAME=pc_6families_staged_box2split;     FAMILIES=[box2,split];                FROM=""; STOP=0.6 ;;
    stripflaps)    NAME=pc_6families_staged_stripflaps;    FAMILIES=[box2,split,strips,corner_flaps]
                   FROM=pc_6families_staged_box2split;     STOP=0.6 ;;
    centerPrecise) NAME=pc_6families_staged_centerPrecise; FAMILIES=$SIX
                   FROM=pc_6families_staged_stripflaps;    STOP=0 ;;
    *) echo "[run] unknown STAGE=$STAGE" >&2; exit 2 ;;
esac
NAME=$NAME$SUFFIX
RUN_NAME=0_$NAME   # the local folder: SAPG reads the leading number as the policy index; wandb gets $NAME

if [ -z "$FROM" ]; then
    START=(--checkpoint "$PRIOR" --checkpoint_load_mode weights --pc_actor_freeze_epochs 50)
else
    FROM=0_$FROM$SUFFIX
    # The previous stage's newest last_* (written when it stopped or reached its epoch cap). None: it did not finish.
    CKPT="$(ls -t outputs/*/*/"$FROM"/nn/last_"$FROM"_ep_*.pth 2>/dev/null | head -1 || true)"
    [ -n "$CKPT" ] || { echo "[run] $FROM left no last_* checkpoint: did it finish?" >&2; exit 2; }
    START=(--checkpoint "$CKPT" --checkpoint_load_mode weights)
fi
echo "[run] $RUN_NAME: families $FAMILIES, from ${CKPT:-$PRIOR}, stop at ${STOP} per family"

EXTRA=()
if [ "${SMOKE:-0}" = 1 ]; then
    EXTRA=(env.scene.num_envs=1536 agent.params.config.max_epochs=10 agent.params.config.minibatch_size=1536
           agent.params.config.central_value_config.minibatch_size=1536 agent.params.config.expl_coef_block_size=256)
else
    EXTRA=(--wandb_activate --wandb_project task_curriculum --wandb_group dec19_pc_6families --wandb_name "$NAME"
           --wandb_tags pcrl multinode "tag:$NAME" --wandb_entity "" --capture_viewer)
fi

export PC_PARAM_AVERAGE=1
exec cluster/multinode_train.sh --task Isaacsimenvs-RigidCloth-Direct-v0 \
    --experiment experiments/dec19_pc_6families/pc_6families.yaml "${START[@]}" \
    --shape_stats_every 25 --stop_family_fold_rate "$STOP" --stop_window_epochs "${STOP_WINDOW:-200}" \
    "${EXTRA[@]}" "env.fold_pool.families=$FAMILIES" agent.params.seed=1 "agent.params.config.name=$RUN_NAME"
