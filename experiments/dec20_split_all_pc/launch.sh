#!/bin/bash
# Submit the split_all_pc training on bos14: 4 x gpu_5090 nodes (an array of run.sh, cluster/multinode_train.sh).
#
#   experiments/dec20_split_all_pc/launch.sh
#   SMOKE=1 experiments/dec20_split_all_pc/launch.sh    # 1536 envs per rank, 10 epochs
#   EXCL=100,101 ...                                     # also keep off these nodes
set -euo pipefail
cd "$(dirname "$0")/../.."
EX="--exclude=bos14-node-[030,032,035,036,040,042,047,051,057,059,062,086,092,094,104,105,109,110,112,120,121,123${EXCL:+,$EXCL}]"
TIME=24:00:00; [ "${SMOKE:-0}" = 1 ] && TIME=01:00:00
cluster/submit.sh "$EX" --partition=gpu_5090 --gres=gpu:1 --array=0-3 --time=$TIME --mem=80G --no-requeue \
    --job-name=px_train_mn env SMOKE="${SMOKE:-0}" experiments/dec20_split_all_pc/run.sh
