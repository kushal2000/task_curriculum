#!/bin/bash
# probe_turning.py (or SCRIPT=record_episodes.py) on one checkpoint in its own training world, deterministic: TAG=<name> CKPT=<pth> [ENVS=2048] probe_turning.sh [overrides]
source "$(dirname "$0")/../_common.sh" --task Isaacsimenvs-RigidCloth-Direct-v0
O=$REPO/outputs/probe_attempts; export PROBE_OUT=$O/turning_${TAG:?}.jsonl REC_OUT=$O/video/$TAG REC_MODULE=isaacsimenvs.scripts.evaluation.eval
[ "${SCRIPT:=probe_turning.py}" = probe_turning.py ] && rm -f "$PROBE_OUT"
exec "${PY[@]}" "experiments/dec21_progress_goal/$SCRIPT" "${HEADLESS[@]}" --task Isaacsimenvs-RigidCloth-Direct-v0 --checkpoint "${CKPT:?}" \
    --policy_config pretrained_policy/config.yaml --experiment auto --num_envs "${ENVS:-2048}" --sapg_expl_coef 0 --max_steps 900 --success_tolerance 0.01 \
    --num_assets_per_type 1 --single_variant --randomize --seed 1 --out "$O/turning_$TAG.json" env.cloth.nan_policy=reset env.termination.gate_curriculum.advance_rate=2.0 "$@"
