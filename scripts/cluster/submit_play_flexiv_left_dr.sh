#!/bin/bash
# Pretrain Play on the Flexiv + LEFT human-like Wuji with all domain randomization on: the left twin of
# submit_play_flexiv_right_dr.sh (same task YAML apart from robot and URDF, same DR, force_scale 5 /
# torque_scale 1), on the CSAIL cluster as a chain of 2-day chunks (sbatch_play_csail.sh), each
# resuming from the newest checkpoint of the one before.
#
#   scripts/cluster/submit_play_flexiv_left_dr.sh [extra hydra overrides...]
#   CHUNKS=4 RUN_BASE=play_flexiv_left_dr PARTITION=vision-pulkitag-h100 scripts/cluster/submit_play_flexiv_left_dr.sh
#   ROBOT=flexiv_wuji_human_like_realtable RUN_BASE=play_flexiv_left_dr_realtable scripts/cluster/submit_play_flexiv_left_dr.sh
#     (the real lab table and its foam pad, PlayFlexivWujiHumanLikeRealTable.yaml)
#
# Refuses a dirty tree, as the right script does, so every chunk runs committed code.
set -euo pipefail
cd "$(dirname "$0")/../.."

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "working tree is dirty; commit first" >&2
    exit 1
fi

CHUNKS="${CHUNKS:-4}"
ROBOT="${ROBOT:-flexiv_wuji_human_like}"
RUN_BASE="${RUN_BASE:-play_flexiv_left_dr}"
PARTITION="${PARTITION:-vision-pulkitag-l40s,vision-pulkitag-h100,vision-pulkitag-a100}"   # first free
DEP=()
for i in $(seq 1 "$CHUNKS"); do
    JID=$(TC_ROOT="$PWD" WRENCH_DR=on sbatch --parsable --job-name="${RUN_BASE}_c${i}" --partition="$PARTITION" \
        "${DEP[@]}" scripts/cluster/sbatch_play_csail.sh "$ROBOT" "$RUN_BASE" \
        env.domain_randomization.force_scale=5.0 \
        env.domain_randomization.torque_scale=1.0 \
        agent.params.config.save_frequency=1000 \
        "$@")
    echo "chunk $i: job $JID"
    DEP=(--dependency=afterany:"$JID")
done
