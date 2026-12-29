#!/bin/bash
# The stages before the lifted states, for every kind of pose on the page:
#   <kind>_approach_used[_relaxed]  sheet flat and untouched, the hand on its way from home: the 15 deg states of <kind>_used[_relaxed]
#                    pulled out from under the sheet (gen_multi.py --approach --pull_bank)
#   <kind>_low       the sheet placed at 10 and 8 deg (solved down from 15)
#   <kind>_used      every angle again with the force rule of 12-27 (two digits at 0.1 N, a digit under 0.05 N is not used), each
#                    state labelled by the digits it really uses; <kind>_used_relaxed: a second, wider search
#   experiments/dec22_reset_bank/submit_stages.sh approach|low|used|used_relaxed [kind ...]
set -euo pipefail
# GPU5090=1: on the RTX 5090 partition (the RTX PRO 6000 one allows 20 nodes a user)
# the excluded nodes: as experiments/dec26_new_plate_physics/launch.sh (node-032 fails at start: /tmp/isaaclab/logs is another user's)
cd "$(dirname "$0")/../.."
R=experiments/dec22_reset_bank
stage=$1; shift
declare -A KIND=(
  [multi_fingers_pinch]="--lifter fingers --other pinch" [multi_fingers_hold]="--lifter fingers --other hold" [multi_fingers_free]="--lifter fingers --other free"
  [multi_thumb_pinch]="--lifter thumb --other pinch"
  [roles_thumb_index_under]="--roles thumb=under index=under" [roles_thumb_index_middle_under]="--roles thumb=under index=under middle=under"
  [roles_index_middle_ring_under]="--roles index=under middle=under ring=under" [roles_middle_ring_pinky_under]="--roles middle=under ring=under pinky=under"
  [roles_index_middle_under]="--roles index=under middle=under" [roles_middle_ring_under]="--roles middle=under ring=under"
  [roles_index_middle_under_thumb_top]="--roles index=under middle=under thumb=top" [roles_index_middle_ring_under_thumb_top]="--roles index=under middle=under ring=under thumb=top"
  [roles_middle_ring_pinky_under_thumb_top]="--roles middle=under ring=under pinky=under thumb=top" [roles_middle_ring_under_thumb_top]="--roles middle=under ring=under thumb=top"
  [roles_index_under_thumb_top]="--roles index=under thumb=top" [roles_thumb_under_index_top]="--roles thumb=under index=top"
  [roles_thumb_under_index_middle_top]="--roles thumb=under index=top middle=top" [roles_thumb_under_index_middle_ring_top]="--roles thumb=under index=top middle=top ring=top"
)
case $stage in approach) extra="--approach";; approach_used|approach_used_relaxed) extra="--approach";; approach_used_from25|approach_used_relaxed_from25) extra="--approach --pull_from 25";; low) extra="--angles 15 10 8";;
  withdraw_used|withdraw_used_relaxed) extra="--withdraw_fractions 0.2 0.3 0.4 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.85";;
  withdraw_used_from25|withdraw_used_relaxed_from25) extra="--pull_from 25 --withdraw_fractions 0.2 0.3 0.4 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.85 0.9";;
  used) extra="--angles 70 55 40 25 15 10 8";; used_relaxed) extra="--angles 15 25 40 55 70 --rounds 8 --arm_home_w 2 --under_from 0.15";; *) echo "approach or low"; exit 1;; esac
for k in "${@:-${!KIND[@]}}"; do
  [ -e $R/results/${k}_$stage/summary.json ] && continue
  pull=""; case $stage in approach_*) src=${stage#approach_}; src=${src%_from25}; pull="--pull_bank $R/results/${k}_$src/bank.pt";; esac
  case $stage in withdraw_*) src=${stage#withdraw_}; lift=${src%_from25}; [ -e $R/results/${k}_approach_$src/bank.pt ] || continue
    pull="--pull_bank $R/results/${k}_$lift/bank.pt --withdraw $R/results/${k}_approach_$src/bank.pt";; esac
  squeue -u "$USER" -h -o %j | grep -qx "reset_bank_${k}_$stage" && continue          # already queued or running
  case $stage in approach_*) [ -e $R/results/${k}_$src/bank.pt ] || continue;; esac      # its lifted states are not there yet
  cluster/submit.sh --time=01:00:00 ${GPU5090:+--partition=gpu_5090 --gres=gpu:rtx5090:1} "--exclude=bos14-node-[030,032,033,035,036,040,042,047,051,057,058,059,062,068,086,092,094,099,100,104,105,109,110,112,116,120,121,123]" --job-name=reset_bank_${k}_$stage $R/run_multi.sh ${KIND[$k]} $extra $pull --out $R/results/${k}_$stage | tail -1
done
