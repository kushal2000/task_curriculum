#!/bin/bash
# One pc_6families training (submitted by launch.sh). RUN picks it:
#
#   RUN            run name (local folder: 0_<name>)   pool            hardware
#   joint          pc_6families_joint                  all six         1 x RTX PRO 6000, 24576 envs (experiments/train.sh)
#   box2split      pc_box2split                        box2, split     4 x RTX 5090, 6144 envs per rank (an array task,
#                                                                      cluster/multinode_train.sh, networks averaged)
#
# From the Play prior: actor only, frozen 50 epochs while the critic warms up. No epoch cap: the run ends once every
# family folds at >= 60% over the last 200 epochs (rank 0's envs) with the gate and off-table curricula at their last
# stage (train.py --stop_at_last_stage).
# RESUME=<run folder>: continue that run from its newest periodic_* / last_* checkpoint (optimizer and epoch
# included) at the curriculum stages its shape_stats.jsonl last recorded (a job past its time limit or on a dead node).
# SMOKE=1: a few epochs at a small size, names with _smoke, no wandb.
set -euo pipefail
cd "$(dirname "$0")/../.."
PRIOR=outputs/intersect_start/rlDagger/play_pc_real_rl_from_dagger_ep55000_fp16.pth   # with our student_env.json
RECIPE=experiments/dec20_pc_6families/pc_6families.yaml
SUFFIX=""; [ "${SMOKE:-0}" = 1 ] && SUFFIX=_smoke

case "${RUN:?RUN=joint|box2split}" in
    joint)     NAME=pc_6families_joint; FAMILIES=[box2,split,corner_flaps,strips,center_precise_vert,center_precise_diag] ;;
    box2split) NAME=pc_box2split;       FAMILIES=[box2,split] ;;
    *) echo "[run] unknown RUN=$RUN" >&2; exit 2 ;;
esac
NAME=$NAME$SUFFIX

if [ -n "${RESUME:-}" ]; then
    CKPT="$(ls "$RESUME"/nn/periodic_*_ep_*.pth "$RESUME"/nn/last_*_ep_*.pth 2>/dev/null \
            | sed -E 's/.*_ep_([0-9]+).*/\1 &/' | sort -n | tail -1 | cut -d" " -f2 || true)"
    [ -n "$CKPT" ] || { echo "[run] no periodic_* / last_* checkpoint in $RESUME/nn" >&2; exit 2; }
    GATE=0; OFF=0   # no shape_stats.jsonl yet (fewer than 25 epochs): the first stages
    [ -s "$RESUME/shape_stats.jsonl" ] && read -r GATE OFF < <(tail -1 "$RESUME/shape_stats.jsonl" | python3 -c \
        'import json, sys; r = json.loads(sys.stdin.read()); print(r["gate_stage"], r["off_table_stage"])')
    START=(--checkpoint "$CKPT" --checkpoint_load_mode resume
           env.termination.gate_curriculum.start_stage="$GATE" env.termination.off_table_curriculum.start_stage="$OFF")
    echo "[run] 0_$NAME: resuming from $CKPT at gate stage $GATE, off-table stage $OFF"
else
    START=(--checkpoint "$PRIOR" --checkpoint_load_mode weights --pc_actor_freeze_epochs 50)
    echo "[run] 0_$NAME: families $FAMILIES, from $PRIOR"
fi

WANDB_ARGS=()
[ "${SMOKE:-0}" = 1 ] || WANDB_ARGS=(--wandb_activate --wandb_project task_curriculum --wandb_group dec20_pc_6families
                                     --wandb_name "$NAME" --wandb_tags pcrl "tag:$NAME" --wandb_entity "" --capture_viewer)
COMMON=(--task Isaacsimenvs-RigidCloth-Direct-v0 --experiment "$RECIPE" "${START[@]}"
        --shape_stats_every 25 --stop_family_fold_rate 0.6 --stop_window_epochs 200 --stop_at_last_stage
        "${WANDB_ARGS[@]}" "env.fold_pool.families=$FAMILIES" agent.params.seed=1 "agent.params.config.name=0_$NAME")

if [ "$RUN" = joint ]; then
    # experiments/train.sh: the PhysX start retries; its own wandb off (the arguments above carry ours). Its
    # SMOKE=1 runs 5 epochs at 192 envs.
    WANDB=0 VIEWER=0 exec experiments/train.sh "${COMMON[@]}"
fi

# 4 nodes: the sizes and the curricula's windows per rank (x 4 = the recipe's).
PER_RANK=(env.scene.num_envs=6144 agent.params.config.minibatch_size=6144
          agent.params.config.central_value_config.minibatch_size=6144 agent.params.config.expl_coef_block_size=1024
          env.termination.gate_curriculum.window_episodes=12500 env.termination.off_table_curriculum.window_episodes=12500)
[ "${SMOKE:-0}" = 1 ] && PER_RANK=(env.scene.num_envs=1536 agent.params.config.minibatch_size=1536
          agent.params.config.central_value_config.minibatch_size=1536 agent.params.config.expl_coef_block_size=256
          agent.params.config.max_epochs=10)
export PC_PARAM_AVERAGE=1
exec cluster/multinode_train.sh "${COMMON[@]}" "${PER_RANK[@]}"
