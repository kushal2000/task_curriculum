#!/bin/bash
# Point-cloud RL from a distilled student (strips_diag_pc_rl.yaml), 1 x RTX PRO 6000 per seed. The settings that kept the fold in
# dec22_goal180_angle_pc (sector120_from_student): proprioception normaliser frozen, actor frozen for 50 epochs while the critic warms
# up, half the teacher's exploration noise, first learning rate 1e-6, the actor's own value head off.
#   STUDENT=<student .pth> [SEEDS="1 2"] launch_rl.sh strips | diag | both
#   ONE_DESIGN=1 ...  only the teacher's design of each family, and the gate from 6 cm on, with its slide penalty (round 2, README.md); GATE=3: from 3 cm on
#   FROM_6CM=1 ...    all five designs, the gate from 6 cm on
#   LAST_4CM=1 ...    the gate curriculum ends at 4 cm (slide penalty 600) instead of 2 cm (1000)
#   EPOCHS=3000 ...   stop there (default: 6000, the recipe)
#   SMOKE=1 ...      6 epochs at full size, no wandb, seed 1
# both: critic and exploration noise start from the strips teacher.
set -euo pipefail
cd "$(dirname "$0")/../.."
source experiments/dec28_pc_strips_diag/_runs.sh
run=${1:?strips | diag | both}
STUDENT=${STUDENT:?the distilled student}; [ -f "$STUDENT" ] || { echo "no $STUDENT" >&2; exit 2; }
case "$run" in
    strips|both) TEACHER=$TEACHER_STRIPS_FULL ;;
    diag) TEACHER=$TEACHER_DIAG_FULL ;;
esac
SEEDS=${SEEDS:-1 2} FREEZE=50 WANDB=1 VIEWER=1 TIME=30:00:00 TAG=pinch_${run}_pcrl_from_student EXTRA=()
declare -A STAGE=([6]=2 [4]=3 [3]=4 [2]=5)
[ "${LATE:-0}" = 1 ] && TAG=${TAG}_late        # critic and noise of the later teachers (_runs.sh)
if [ "${ONE_DESIGN:-0}" = 1 ]; then GATE=${GATE:-6}; TAG=${TAG}_onedesign_gate${GATE}cm; EXTRA+=(${DESIGN[$run]} env.termination.gate_curriculum.start_stage=${STAGE[$GATE]}); fi
if [ "${FROM_6CM:-0}" = 1 ]; then TAG=${TAG}_gate6cm; EXTRA+=(env.termination.gate_curriculum.start_stage=2); fi
if [ "${LAST_4CM:-0}" = 1 ]; then
    TAG=${TAG}_last4cm
    EXTRA+=("env.termination.gate_curriculum.max_in_place_dist=[0.12,0.09,0.06,0.04]"
            "env.termination.gate_curriculum.slide_penalty_scale=[0.0,200.0,400.0,600.0]")
fi
[ -n "${EPOCHS:-}" ] && EXTRA+=(agent.params.config.max_epochs=$EPOCHS)
if [ "${SMOKE:-0}" = 1 ]; then SEEDS=1 FREEZE=3 WANDB=0 VIEWER=0 TIME=01:00:00 TAG=${TAG}_smoke; EXTRA+=(agent.params.config.max_epochs=6); fi
WAIT=${WAIT:-0}      # the run folder is named by the second: jobs that start together would share it
for seed in $SEEDS; do
    echo "$run seed $seed $(cluster/submit.sh --chdir="$PWD" --time=$TIME --no-requeue --job-name=px_train "$EXCLUDE" \
        bash -c 'sleep "$0"; for k in 1 2 3; do "$@" && exit 0; echo "[launch] attempt $k failed"; done; exit 1' $WAIT \
        env SMOKE=0 WANDB=$WANDB VIEWER=$VIEWER RUN_TAG=$TAG "$PWD/experiments/train.sh" --task Isaacsimenvs-RigidCloth-Direct-v0 \
        --experiment experiments/dec28_pc_strips_diag/strips_diag_pc_rl.yaml "${SHEET[$run]}" \
        --pc_init_student "$STUDENT" --pc_init_sigma "$TEACHER" --pc_init_sigma_scale 0.5 --critic_checkpoint "$TEACHER" --pc_freeze_norm \
        ++agent.params.config.use_experimental_cv=False \
        --pc_actor_freeze_epochs $FREEZE --shape_stats_every 25 agent.params.seed=$seed ${EXTRA[@]+"${EXTRA[@]}"})"
    WAIT=$((WAIT + 40))
done
