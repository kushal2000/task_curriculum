#!/bin/bash
# How many fingers fold the sheet: one checkpoint in its own training world (run.json next to it, DR on),
# deterministic, 1024 envs, one episode each. eval.py's fold_progress_fingers: the share of the fold
# progress made with n fingers on the sheet, and each finger's contact on the moving half per angle bin.
#
#   cluster/submit.sh --time=01:00:00 experiments/dec21_angle_progress/eval_fingers.sh <run dir name> <epoch> [overrides]
#   e.g. ... eval_fingers.sh 0_pxpool_split_d0d1_goal180_angle_s2_457745 3000
# Output: experiments/dec21_angle_progress/eval_fingers/<run dir name>_ep<epoch>.json
RUN="$1"; EPOCH="$2"; shift 2
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh" --task Isaacsimenvs-RigidCloth-Direct-v0
CKPT=$(ls outputs/*/*/"$RUN"/nn/snap_"$RUN"_ep_"$EPOCH".pth | tail -1)
[ -f "$CKPT" ] || { echo "[eval_fingers] no checkpoint for $RUN epoch $EPOCH" >&2; exit 1; }
OUT=experiments/dec21_angle_progress/eval_fingers/${RUN}_ep${EPOCH}.json
mkdir -p "$(dirname "$OUT")"
provenance eval_fingers
run_watched "eval_fingers_${RUN}_ep${EPOCH}" "${PY[@]}" -m isaacsimenvs.scripts.evaluation.eval "${HEADLESS[@]}" \
    --task Isaacsimenvs-RigidCloth-Direct-v0 --checkpoint "$CKPT" --policy_config pretrained_policy/config.yaml \
    --experiment auto --num_envs 1024 --sapg_expl_coef 0 --max_steps 900 --success_tolerance 0.01 \
    --num_assets_per_type 1 --single_variant --randomize --seed 1 --out "$OUT" env.cloth.nan_policy=reset "$@"
[ -s "$OUT" ] || { echo "[eval_fingers] $OUT FAILED"; exit 1; }
