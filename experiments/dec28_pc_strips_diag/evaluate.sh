#!/bin/bash
# A policy from home in the students' world, every env's first episode, deterministic (dec21's probe_drift.py): success at the 6 cm gate
# and the sheet's drift per episode -> results/<name>.jsonl; compare_table.py prints it.
#   cluster/submit.sh --time=01:00:00 experiments/dec28_pc_strips_diag/evaluate.sh <name>:<sheets>:<policy .pth> ...
#     sheets    strips | diag | both, the teachers' designs; <sheets>_all: all five designs of each family
#     a name that starts with "teacher" is a keypoint policy: clean keypoints without delay, the action delay stays (as in the distillation)
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh" --task Isaacsimenvs-RigidCloth-Direct-v0
source experiments/dec28_pc_strips_diag/_runs.sh
OUTDIR=$REPO/experiments/dec28_pc_strips_diag/results; mkdir -p "$OUTDIR"
provenance evaluate
rc=0
for spec in "$@"; do
    IFS=: read -r name sheets ckpt <<<"$spec"
    [ -f "$ckpt" ] || { echo "[evaluate] no $ckpt"; rc=1; continue; }      # the player goes on with untrained weights
    ARGS=("${SHEET[${sheets%_all}]}")
    [[ "$sheets" == *_all ]] && ARGS+=(env.fold_pool.family_designs=null) || ARGS+=(${DESIGN[$sheets]})
    [[ "$name" == teacher* ]] && ARGS+=(env.obs.object=keypoints env.domain_randomization.proprio.delay_max=0 env.domain_randomization.pointcloud.delay_max=0
        "env.domain_randomization.pointcloud.depth_noise_std_range=[0.0,0.0]" "env.domain_randomization.pointcloud.drop_prob_range=[0.0,0.0]")
    export PROBE_OUT=$OUTDIR/$name.jsonl; rm -f "$PROBE_OUT"
    run_watched "evaluate_${name}_$JOB" "${PY[@]}" experiments/dec21_angle_progress/probe_drift.py "${HEADLESS[@]}" \
        --task Isaacsimenvs-RigidCloth-Direct-v0 --checkpoint "$ckpt" --policy_config pretrained_policy/config.yaml \
        --experiment experiments/dec28_pc_strips_diag/strips_diag_pc.yaml --num_envs 4096 --sapg_expl_coef 0 --max_steps 700 \
        --success_tolerance 0.01 --num_assets_per_type 1 --single_variant --randomize --seed 1 --out "$OUTDIR/$name.json" "${ARGS[@]}"
    [ -s "$PROBE_OUT" ] && echo "{\"sheets\": \"$sheets\", \"checkpoint\": \"$ckpt\"}" >"$OUTDIR/$name.meta.json" || { echo "[evaluate] $name FAILED"; rc=1; }
done
exit $rc
