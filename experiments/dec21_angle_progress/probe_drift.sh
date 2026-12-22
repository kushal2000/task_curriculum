#!/bin/bash
# probe_drift.py on both kept policies, one after the other on one GPU: each in its own training world (DR on),
# deterministic, 4096 envs, one episode each, the gate at the stage the training is in.
#   cluster/submit.sh --time=01:00:00 experiments/dec21_angle_progress/probe_drift.sh
# Output: experiments/dec21_angle_progress/probe_drift/<name>.jsonl (+ eval.py's .json)
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh" --task Isaacsimenvs-RigidCloth-Direct-v0
OUTDIR=$REPO/experiments/dec21_angle_progress/probe_drift; mkdir -p "$OUTDIR"
provenance probe_drift
probe() {  # <run dir name> <epoch> <gate stage>
    local run="$1" epoch="$2" stage="$3" ckpt name="$1_ep$2"
    ckpt=$(ls outputs/*/*/"$run"/nn/snap_"$run"_ep_"$epoch".pth | tail -1)
    export PROBE_OUT=$OUTDIR/$name.jsonl; rm -f "$PROBE_OUT"
    run_watched "probe_drift_$name" "${PY[@]}" experiments/dec21_angle_progress/probe_drift.py "${HEADLESS[@]}" \
        --task Isaacsimenvs-RigidCloth-Direct-v0 --checkpoint "$ckpt" --policy_config pretrained_policy/config.yaml \
        --experiment auto --num_envs "${NUM_ENVS:-4096}" --sapg_expl_coef 0 --max_steps 900 --success_tolerance 0.01 \
        --num_assets_per_type 1 --single_variant --randomize --seed 1 --out "$OUTDIR/$name.json" \
        env.cloth.nan_policy=reset env.termination.gate_curriculum.start_stage="$stage" \
        env.termination.gate_curriculum.advance_rate=2.0
    [ -s "$PROBE_OUT" ] || { echo "[probe_drift] $name FAILED"; return 1; }
}
rc=0
probe 0_pxpool_split_d0d1_goal180_angle_s2_457745 "${EP_ANGLE:-5700}" 2 || rc=1
probe 0_pxpool_split_d0d1_goal180_angle_faredge_s1_457746 "${EP_FAREDGE:-5800}" 3 || rc=1
exit $rc
