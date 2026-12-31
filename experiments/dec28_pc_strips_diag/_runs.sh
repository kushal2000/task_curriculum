# Sourced: SHEET[<student>] the overrides of its sheets, TEACHER_* the keypoint teachers (dec27_agentReset, chosen 2026-12-28 21:50 ET).
STRIPS_RUN=0_pxpool_strips_prior_gate_pinch_s1_473906
DIAG_RUN=0_pxpool_diag_prior_gate_pinch_s1_473885
TEACHER_STRIPS=outputs/2026-12-28/01-17-07/$STRIPS_RUN/nn/snap_${STRIPS_RUN}_ep_5900.pth
TEACHER_DIAG=outputs/2026-12-28/00-59-49/$DIAG_RUN/nn/snap_${DIAG_RUN}_ep_6500.pth
# ... and their full checkpoints (critic, exploration noise), copied before training rotated them away
TEACHER_STRIPS_FULL=outputs/distill/pinch_teachers/strips_ep5900_full.pth
TEACHER_DIAG_FULL=outputs/distill/pinch_teachers/diag_ep6500_full.pth
if [ "${LATE:-0}" = 1 ]; then      # the same two runs later (2026-12-29 05:00 ET): strips 50.0 -> 58.4 %, diag 70.6 -> 77.1 %
    TEACHER_STRIPS=${TEACHER_STRIPS/ep_5900/ep_8000} TEACHER_DIAG=${TEACHER_DIAG/ep_6500/ep_8800}
    TEACHER_STRIPS_FULL=outputs/distill/pinch_teachers/strips_ep8000_full.pth
    TEACHER_DIAG_FULL=outputs/distill/pinch_teachers/diag_ep8800_full.pth
fi
declare -A SHEET=(
    [strips]="env.fold_pool.families=[strips]"
    [diag]="env.fold_pool.families=[center_precise_diag]"
    [both]="env.fold_pool.families=[strips,center_precise_diag]"
)
declare -A DESIGN=(
    [strips]="env.fold_pool.family_designs=[strips/d2] env.fold_pool.merged_view=false"     # one shape: nothing to merge
    [diag]="env.fold_pool.family_designs=[center_precise_diag/d1]"
    [both]="env.fold_pool.family_designs=[strips/d2,center_precise_diag/d1]"
)
EXCLUDE="--exclude=bos14-node-[030,032,033,034,035,036,040,042,047,048,049,051,057,058,059,062,068,070,086,092,094,099,100,104,105,109,110,112,116,120,121,123]"
