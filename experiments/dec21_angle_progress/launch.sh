#!/bin/bash
# Submit the dec21_angle_progress runs on bos14, two seeds each (an array of 2: index k trains seed k + 1).
# README.md has the table. One GPU each, 6000 epochs (about 21 h; 2000 epochs about 7 h).
#
#   experiments/dec21_angle_progress/launch.sh                       # all four
#   experiments/dec21_angle_progress/launch.sh goal180_angle ...     # only the named ones
#   SMOKE=1 experiments/dec21_angle_progress/launch.sh               # 5 epochs at 192 envs each
# goal180_angle_graded3f_nothumb (progress_thumb) runs from the git branch yiboc/2026-12-22_snapshot_before_cleanup only.
set -euo pipefail
cd "$(dirname "$0")/../.."

declare -A RUNS=(
    [goal150to180_keypointerr]="env.cloth.goal_angle_deg=[150,180]"
    [goal180_keypointerr]=""
    [goal180_angle]="env.reward.fold_progress=angle"
    [goal180_angle_faredge]="env.reward.fold_progress=angle env.reward.approach_target=far_edge"
)
ORDER=(goal150to180_keypointerr goal180_keypointerr goal180_angle goal180_angle_faredge)
[ $# -gt 0 ] && ORDER=("$@")
TIME=28:00:00; [ "${SMOKE:-0}" = 1 ] && TIME=00:40:00
for run in "${ORDER[@]}"; do
    [ -n "${RUNS[$run]+x}" ] || { echo "[launch] unknown run $run" >&2; exit 2; }
    read -r -a overrides <<<"${RUNS[$run]}"
    job=$(cluster/submit.sh --array=0-1 --time=$TIME env SMOKE="${SMOKE:-0}" RUN_TAG="split_d0d1_$run" experiments/train.sh \
        --task Isaacsimenvs-RigidCloth-Direct-v0 --experiment experiments/dec21_angle_progress/split_angle.yaml \
        --checkpoint pretrained_policy/flexiv_right_wuji/nov8_dr_friction_0p5.pth "${overrides[@]}")
    echo "split_d0d1_$run $job"
done
