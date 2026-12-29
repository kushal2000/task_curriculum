#!/bin/bash
# Lifted and flat-stage starts on a sheet whose halves bend (strips_d2, center_precise_d1), several kinds of pose per GPU at once:
#   run_sheets.sh <results folder> <design> <smallest side m> <largest side m> <tag> <used|used_relaxed> <per_cell> <kind> [kind ...]
# Each kind: gen_multi.py for the lifted states (4 s to settle, digits without load go further in: --load_mm), then --approach
# from its 25 deg states (40 where the thumb lifts). A folder with summary.json is skipped.
set -uo pipefail
cd "$(dirname "$0")/../.."
R=experiments/dec22_reset_bank
folder=$1 design=$2 lo=$3 hi=$4 tag=$5 stage=$6 cell=$7; shift 7
declare -A KIND=(
  [fingers_free]="--lifter fingers --other free" [fingers_pinch]="--lifter fingers --other pinch" [thumb_pinch]="--lifter thumb --other pinch"
  [thumb_index_under]="--roles thumb=under index=under" [index_middle_under]="--roles index=under middle=under" [middle_ring_under]="--roles middle=under ring=under"
  [index_middle_ring_under]="--roles index=under middle=under ring=under" [middle_ring_pinky_under]="--roles middle=under ring=under pinky=under"
  [index_middle_under_thumb_top]="--roles index=under middle=under thumb=top" [middle_ring_under_thumb_top]="--roles middle=under ring=under thumb=top"
  [index_middle_ring_under_thumb_top]="--roles index=under middle=under ring=under thumb=top" [middle_ring_pinky_under_thumb_top]="--roles middle=under ring=under pinky=under thumb=top"
  [thumb_under_index_middle_top]="--roles thumb=under index=top middle=top" [thumb_under_index_middle_ring_top]="--roles thumb=under index=top middle=top ring=top"
)
SHEET=("env.fold_pool.shapes=[$design]" "env.fold_pool.size_range=[$lo,$hi]")
EXTRA=(); [ "$stage" = used_relaxed ] && EXTRA=(--angles 15 25 40 55 70 --rounds 8 --arm_home_w 2 --under_from 0.15)
one() {
  local lifted=$R/$folder/$1_${stage}$tag flat=$R/$folder/$1_approach_${stage}$tag
  local pull=25; case $1 in thumb_pinch|thumb_under_*) pull=40;; esac        # the thumb gets under a sheet at 25 deg too rarely
  [ -e $lifted/summary.json ] || $R/run_multi.sh --design $design ${KIND[$1]} "${EXTRA[@]}" --settle_steps 240 --load_mm 8 --per_cell $cell --out $lifted "${SHEET[@]}" > slurm_logs/sheets_${folder}_$1_${stage}$tag.log 2>&1
  [ -e $lifted/bank.pt ] || { echo "[sheets] FAILED $1 lifted"; return; }
  [ -e $flat/summary.json ] || $R/run_multi.sh --design $design ${KIND[$1]} --approach --pull_from $pull --pull_bank $lifted/bank.pt --per_cell $cell --out $flat "${SHEET[@]}" > slurm_logs/sheets_${folder}_$1_approach_${stage}$tag.log 2>&1
  [ -e $flat/summary.json ] && echo "[sheets] done $1" || echo "[sheets] FAILED $1 flat"
}
for k in "$@"; do one "$k" & sleep 15; done
wait
