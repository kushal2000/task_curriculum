#!/bin/bash
# Runs only from the git branch yiboc/2026-12-22_snapshot_before_cleanup (progress_thumb, lift_weights: removed since).
# Submit the dec22_multifinger_finetune runs on bos14, two seeds each (array index k trains seed k + 1).
# README.md has the table. Every run continues from the same folding policy (FROM) for 3000 epochs (about 10 h).
#
#   experiments/dec22_multifinger_finetune/launch.sh                 # all
#   experiments/dec22_multifinger_finetune/launch.sh <run> ...       # only the named ones
#   MAX_EPOCHS=5505 WANDB=0 TIME=00:40:00 experiments/dec22_multifinger_finetune/launch.sh <run>   # 5 epochs at full size (a resume needs the same env count)
set -euo pipefail
cd "$(dirname "$0")/../.."

# A FULL checkpoint (a copy of the run's periodic_*: optimizer, central critic, curriculum stage), resumed: the
# epoch counter goes on from 5500. Starting from a snap_* (actor only: fresh Adam moments, fresh critic) lost the
# fold in the first update (KL 9.5; jobs 459389-459391, cancelled).
FROM=experiments/dec22_multifinger_finetune/from/goal180_angle_s2_ep5500_full.pth
ANGLE="env.reward.fold_progress=angle env.multi_finger.progress_thumb=false agent.params.config.max_epochs=${MAX_EPOCHS:-8500}"
declare -A RUNS=(
    [finetune_graded3f_nothumb]="$ANGLE env.multi_finger.progress_weights=[0,0.2,0.5,1]"
    [finetune_strict3f_nothumb]="$ANGLE env.multi_finger.progress_weights=[0,0,0.1,1]"
    [finetune_graded3f_nothumb_lift3f]="$ANGLE env.multi_finger.progress_weights=[0,0.2,0.5,1] env.multi_finger.lift_weights=[0,0.2,0.5,1]"
)
ORDER=(finetune_graded3f_nothumb finetune_strict3f_nothumb finetune_graded3f_nothumb_lift3f)
[ $# -gt 0 ] && ORDER=("$@")
TIME=${TIME:-16:00:00}
for run in "${ORDER[@]}"; do
    [ -n "${RUNS[$run]+x}" ] || { echo "[launch] unknown run $run" >&2; exit 2; }
    read -r -a overrides <<<"${RUNS[$run]}"
    job=$(cluster/submit.sh --array=0-1 --time=$TIME env LOAD_MODE=resume WANDB="${WANDB:-1}" RUN_TAG="split_d0d1_$run" experiments/train.sh \
        --task Isaacsimenvs-RigidCloth-Direct-v0 --experiment experiments/dec21_angle_progress/split_angle.yaml \
        --checkpoint "$FROM" "${overrides[@]}")
    echo "split_d0d1_$run $job"
done
