#!/bin/bash
# Distil goal180_angle seed 2 (epoch 7200) into a point-cloud student on folds towards the robot (README.md), 1 x RTX PRO 6000.
#   experiments/dec22_goal180_angle_pc/launch.sh           the student: 3000 iterations, DAgger, control handed over in 300
#   experiments/dec22_goal180_angle_pc/launch.sh teacher   130 iterations with the teacher in control throughout: its success
#                                                         rate in this world (log.jsonl, teacher_success)
#   experiments/dec22_goal180_angle_pc/launch.sh teacher_nodelay   the same without the action delay
set -euo pipefail
cd "$(dirname "$0")/../.."
TEACHER=outputs/2026-12-22/11-47-01/0_pxpool_split_d0d1_goal180_angle_continue_s2_460509/nn/snap_0_pxpool_split_d0d1_goal180_angle_continue_s2_460509_ep_7200.pth
ITERS=3000 EXTRA="--beta_iters 300" TIME=08:00:00 NAME=goal180_angle_pc
case "${1:-student}" in
    student) ;;
    teacher) ITERS=130 EXTRA="--beta_iters 1000000000" TIME=01:00:00 NAME=${NAME}_teacher_drives ;;
    teacher_nodelay) ITERS=130 EXTRA="--beta_iters 1000000000 env.domain_randomization.action.delay_max=0" TIME=01:00:00
                     NAME=${NAME}_teacher_drives_nodelay ;;
    *) echo "unknown run $1" >&2; exit 2 ;;
esac
cluster/submit.sh --time=$TIME --no-requeue --job-name="distill_${1:-student}" \
    "--exclude=bos14-node-[030,032,035,036,040,042,047,051,057,059,062,086,092,094,099,100,104,105,109,110,112,116,120,121,123]" \
    env FOLD= SEED=1 TEACHER=$TEACHER EXPERIMENT=experiments/dec22_goal180_angle_pc/goal180_angle_pc.yaml \
    NAME=$NAME ITERS=$ITERS "EXTRA=$EXTRA" experiments/distill.sh
