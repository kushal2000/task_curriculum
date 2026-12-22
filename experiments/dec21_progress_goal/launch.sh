#!/bin/bash
# RUN=<see run.sh> [SMOKE=1] experiments/dec21_progress_goal/launch.sh   -- 4 x RTX 5090, or HW=pro6000: 1 x RTX PRO 6000
set -euo pipefail
cd "$(dirname "$0")/../.."
TIME=${TIME:-24:00:00}; [ "${SMOKE:-0}" = 1 ] && TIME=00:40:00
RES=(--partition=gpu_5090 --gres=gpu:1 --array=0-3 --mem=80G --job-name=px_train_mn)
[ "${HW:-mn}" = pro6000 ] && RES=(--partition=gpu_a100 --gres=gpu:rtxpro6000:1 --job-name=px_train)
cluster/submit.sh "--exclude=bos14-node-[030,032,035,036,040,042,047,051,057,059,062,086,092,094,100,104,105,109,110,112,116,120,121,123${EXCL:+,$EXCL}]" \
    "${RES[@]}" --time=$TIME --no-requeue \
    env HW="${HW:-mn}" RUN="${RUN:?see run.sh}" SMOKE="${SMOKE:-0}" EPOCHS="${EPOCHS:-3000}" experiments/dec21_progress_goal/run.sh
