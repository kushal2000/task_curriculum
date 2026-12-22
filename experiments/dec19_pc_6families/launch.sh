#!/bin/bash
# Submit the pc_6families trainings on bos14: each one 4 x gpu_5090 nodes (an array of run.sh, cluster/multinode_train.sh).
#
#   RUN=joint  experiments/dec19_pc_6families/launch.sh    # pc_6families_joint
#   RUN=staged experiments/dec19_pc_6families/launch.sh    # box2split, then stripflaps, then centerPrecise
#   SMOKE=1 RUN=... ...                                     # the same at 1536 envs per rank, 10 epochs
#   EXCL=100,101 RUN=...                                    # also keep off these nodes (e.g. one whose PhysX start hung)
#
# The staged runs are three jobs: each waits for the one before (afterok) and starts from its last checkpoint.
set -euo pipefail
cd "$(dirname "$0")/../.."
EX="--exclude=bos14-node-[030,032,035,036,040,042,047,051,057,059,062,086,092,094,104,105,109,110,112,120,121,123${EXCL:+,$EXCL}]"
TIME=12:00:00; [ "${SMOKE:-0}" = 1 ] && TIME=01:00:00

submit() {  # <stage> [sbatch options]
    local stage=$1; shift
    cluster/submit.sh "$EX" --partition=gpu_5090 --gres=gpu:1 --array=0-3 --time=$TIME --mem=80G --no-requeue \
        --job-name=px_train_mn "$@" env STAGE="$stage" SMOKE="${SMOKE:-0}" experiments/dec19_pc_6families/run.sh
}

case "${RUN:?RUN=joint|staged}" in
    joint)  echo "joint: $(submit joint)" ;;
    staged) a=$(submit box2split)
            b=$(submit stripflaps --dependency=afterok:$a)
            c=$(submit centerPrecise --dependency=afterok:$b)
            echo "box2split: $a  stripflaps: $b  centerPrecise: $c" ;;
    *) echo "RUN=joint|staged" >&2; exit 2 ;;
esac
