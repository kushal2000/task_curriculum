#!/bin/bash
# Distil the keypoint policies into point-cloud students (strips_diag_pc.yaml, README.md), 1 x RTX PRO 6000 each.
#   launch.sh strips | diag     one sheet, its own teacher, 4096 envs
#   launch.sh both              one student for the two sheets, half the envs each, every env labelled by its own sheet's teacher; 8192 envs
#   LATE=1 STUDENT=<pth> launch.sh <run>   the later teachers (_runs.sh), from a 3000-iteration student on to 5000
#   SMOKE=1 launch.sh <run>     30 iterations at 256 envs
set -euo pipefail
cd "$(dirname "$0")/../.."
source experiments/dec28_pc_strips_diag/_runs.sh
NAME=pc ITERS=3000 START="--beta_iters 300"
[ -n "${STUDENT:-}" ] && NAME=pc_late ITERS=5000 START="--student $STUDENT --beta_iters 50"
for run in "$@"; do
    case "$run" in
        strips) TEACHER=$TEACHER_STRIPS ENVS=4096 TIME=04:00:00 ;;
        diag) TEACHER=$TEACHER_DIAG ENVS=4096 TIME=04:00:00 ;;
        both) TEACHER="strips=$TEACHER_STRIPS center_precise_diag=$TEACHER_DIAG" ENVS=8192 TIME=08:00:00 ;;
        *) echo "unknown run $run" >&2; exit 2 ;;
    esac
    EXTRA="$START ${SHEET[$run]} ${DESIGN[$run]}" MODE=train
    [ "${SMOKE:-0}" = 1 ] && MODE=smoke TIME=00:40:00 EXTRA="${SHEET[$run]} ${DESIGN[$run]}"
    echo "$run $(cluster/submit.sh --chdir="$PWD" --time=$TIME --no-requeue --job-name="distill_$run" "$EXCLUDE" \
        env MODE=$MODE SEED=1 "TEACHER=$TEACHER" EXPERIMENT=experiments/dec28_pc_strips_diag/strips_diag_pc.yaml \
        NAME=pinch_${run}_$NAME ENVS=$ENVS ITERS=$ITERS "EXTRA=$EXTRA" "$PWD/experiments/distill.sh")"
done
