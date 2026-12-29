#!/bin/bash
# How the student and its teacher fold under the RL exploration noise (noise_probe.py): compare.sh's world and episodes,
# with 0.3 / 0.5 / 1 x the teacher's training sigma on the actions of both. Without noise: compare.sh.
#   cluster/submit.sh --time=01:30:00 experiments/dec22_goal180_angle_pc/noise_probe.sh
# Output: compare/{student,teacher}_noise{0.3,0.5,1}.{json,jsonl}; then compare_table.py student_noise0.3 ...
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh" --task Isaacsimenvs-RigidCloth-Direct-v0
STUDENT=outputs/distill/goal180_angle_pc_s1_460623/student_last.pth
TEACHER=outputs/2026-12-22/11-47-01/0_pxpool_split_d0d1_goal180_angle_continue_s2_460509/nn/snap_0_pxpool_split_d0d1_goal180_angle_continue_s2_460509_ep_7200.pth
OUTDIR=$REPO/experiments/dec22_goal180_angle_pc/compare; mkdir -p "$OUTDIR"
export NOISE_SIGMA_FROM=$TEACHER
provenance noise_probe
probe() {  # <name> <checkpoint> <overrides...>
    local name=$1 ckpt=$2; shift 2
    export PROBE_OUT=$OUTDIR/$name.jsonl; rm -f "$PROBE_OUT"
    run_watched "noise_${name}_$JOB" "${PY[@]}" experiments/dec22_goal180_angle_pc/noise_probe.py "${HEADLESS[@]}" \
        --task Isaacsimenvs-RigidCloth-Direct-v0 --checkpoint "$ckpt" --policy_config pretrained_policy/config.yaml \
        --experiment experiments/dec22_goal180_angle_pc/goal180_angle_pc.yaml --num_envs 4096 --sapg_expl_coef 0 --max_steps 900 \
        --success_tolerance 0.01 --num_assets_per_type 1 --single_variant --randomize --seed 1 --out "$OUTDIR/$name.json" "$@"
    [ -s "$PROBE_OUT" ] && [ -s "$OUTDIR/$name.json" ] || { echo "[noise_probe] $name FAILED"; return 1; }
}
rc=0
for s in ${SCALES:-1 0.5 0.3}; do
    export NOISE_SCALE=$s
    probe "student_noise$s" "$STUDENT" || rc=1
    probe "teacher_noise$s" "$TEACHER" env.obs.object=keypoints env.domain_randomization.proprio.delay_max=0 \
        env.domain_randomization.pointcloud.delay_max=0 "env.domain_randomization.pointcloud.depth_noise_std_range=[0.0,0.0]" \
        "env.domain_randomization.pointcloud.drop_prob_range=[0.0,0.0]" || rc=1
done
exit $rc
