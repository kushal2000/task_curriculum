#!/bin/bash
# probe_drift.py on one checkpoint (see probe_drift.sh, which runs the two kept policies):
#   cluster/submit.sh --time=01:00:00 experiments/dec21_angle_progress/probe_drift_one.sh <run dir name> <epoch> <gate stage>
# Output: experiments/dec21_angle_progress/probe_drift/<run>_ep<epoch>.jsonl (+ eval.py's .json)
RUN="$1"; EPOCH="$2"; STAGE="$3"
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh" --task Isaacsimenvs-RigidCloth-Direct-v0
OUTDIR=$REPO/experiments/dec21_angle_progress/probe_drift; mkdir -p "$OUTDIR"
provenance probe_drift
name="${RUN}_ep${EPOCH}"
ckpt=$(ls outputs/*/*/"$RUN"/nn/snap_"$RUN"_ep_"$EPOCH".pth | tail -1)
export PROBE_OUT=$OUTDIR/$name.jsonl; rm -f "$PROBE_OUT"
run_watched "probe_drift_$name" "${PY[@]}" experiments/dec21_angle_progress/probe_drift.py "${HEADLESS[@]}" \
    --task Isaacsimenvs-RigidCloth-Direct-v0 --checkpoint "$ckpt" --policy_config pretrained_policy/config.yaml \
    --experiment auto --num_envs "${NUM_ENVS:-4096}" --sapg_expl_coef 0 --max_steps 900 --success_tolerance 0.01 \
    --num_assets_per_type 1 --single_variant --randomize --seed 1 --out "$OUTDIR/$name.json" \
    env.cloth.nan_policy=reset env.termination.gate_curriculum.start_stage="$STAGE" \
    env.termination.gate_curriculum.advance_rate=2.0
[ -s "$PROBE_OUT" ] || { echo "[probe_drift] $name FAILED"; exit 1; }
