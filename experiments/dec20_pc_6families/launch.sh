#!/bin/bash
# Submit a pc_6families training on bos14 (run.sh says what each one is):
#
#   RUN=joint     experiments/dec20_pc_6families/launch.sh   # 1 x RTX PRO 6000 (gpu_a100)
#   RUN=box2split experiments/dec20_pc_6families/launch.sh   # 4 x RTX 5090 (an array of run.sh)
#   SMOKE=1 RUN=... ...                                       # a few epochs, small
#   RESUME=<run folder> RUN=... ...                           # continue that run (run.sh)
#   EXCL=101,102 RUN=...                                      # also keep off these nodes
#
# 7 days, the partitions' limit; a run still going then is resumed (RESUME=).
set -euo pipefail
cd "$(dirname "$0")/../.."
EX="--exclude=bos14-node-[030,032,035,036,040,042,047,051,057,059,062,086,092,094,100,104,105,109,110,112,116,120,121,123${EXCL:+,$EXCL}]"
TIME=7-00:00:00; [ "${SMOKE:-0}" = 1 ] && TIME=01:00:00
VARS=(env RUN="${RUN:?RUN=joint|box2split}" SMOKE="${SMOKE:-0}" RESUME="${RESUME:-}")

case "$RUN" in
    joint)     cluster/submit.sh "$EX" --partition=gpu_a100 --gres=gpu:rtxpro6000:1 --time=$TIME --no-requeue \
                   --job-name=px_train "${VARS[@]}" experiments/dec20_pc_6families/run.sh ;;
    box2split) cluster/submit.sh "$EX" --partition=gpu_5090 --gres=gpu:1 --array=0-3 --time=$TIME --mem=80G \
                   --no-requeue --job-name=px_train_mn "${VARS[@]}" experiments/dec20_pc_6families/run.sh ;;
    *) echo "RUN=joint|box2split" >&2; exit 2 ;;
esac
