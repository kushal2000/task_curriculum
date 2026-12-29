#!/bin/bash
# The student against its teacher in the student's world (goal180_angle_pc.yaml): 4096 episodes each, same seed,
# deterministic, with dec21's probe_drift.py (success, drift, turn, holds per episode) and eval.py's finger shares.
# The teacher reads its clean keypoints without the proprioception delay, as in the distillation; the action delay is on for both.
#   cluster/submit.sh --time=01:00:00 experiments/dec22_goal180_angle_pc/compare.sh <student .pth>
#   ... env NAME=<name> .../compare.sh <policy .pth>      # an RL checkpoint, saved as <name>, without the teacher
# Output: experiments/dec22_goal180_angle_pc/compare/{student,teacher}.{json,jsonl}
STUDENT="${1:-}"                  # none: the teacher alone
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh" --task Isaacsimenvs-RigidCloth-Direct-v0
TEACHER=outputs/2026-12-22/11-47-01/0_pxpool_split_d0d1_goal180_angle_continue_s2_460509/nn/snap_0_pxpool_split_d0d1_goal180_angle_continue_s2_460509_ep_7200.pth
OUTDIR=$REPO/experiments/dec22_goal180_angle_pc/compare; mkdir -p "$OUTDIR"
provenance compare
probe() {  # <name> <checkpoint> <overrides...>
    local name=$1 ckpt=$2; shift 2
    export PROBE_OUT=$OUTDIR/$name.jsonl; rm -f "$PROBE_OUT"
    run_watched "compare_${name}_$JOB" "${PY[@]}" experiments/dec21_angle_progress/probe_drift.py "${HEADLESS[@]}" \
        --task Isaacsimenvs-RigidCloth-Direct-v0 --checkpoint "$ckpt" --policy_config pretrained_policy/config.yaml \
        --experiment experiments/dec22_goal180_angle_pc/goal180_angle_pc.yaml --num_envs 4096 --sapg_expl_coef 0 --max_steps 900 \
        --success_tolerance 0.01 --num_assets_per_type 1 --single_variant --randomize --seed 1 --out "$OUTDIR/$name.json" "$@"
    [ -s "$PROBE_OUT" ] && [ -s "$OUTDIR/$name.json" ] || { echo "[compare] $name FAILED"; return 1; }
}
rc=0
[ -z "$STUDENT" ] || probe "${NAME:-student}" "$STUDENT" || rc=1
[ -z "${NAME:-}" ] || exit $rc      # a named policy (an RL checkpoint): alone, the teacher has not changed
probe teacher "$TEACHER" env.obs.object=keypoints env.domain_randomization.proprio.delay_max=0 \
    env.domain_randomization.pointcloud.delay_max=0 "env.domain_randomization.pointcloud.depth_noise_std_range=[0.0,0.0]" \
    "env.domain_randomization.pointcloud.drop_prob_range=[0.0,0.0]" || rc=1
exit $rc
