#!/bin/bash
# Point-cloud RL of goal180_angle from the point-cloud Play prior (goal180_angle_pc_rl.yaml), 1 x RTX PRO 6000 per seed.
#   experiments/dec22_goal180_angle_pc/launch_rl.sh sector120       goals within 60 deg of 90 deg (towards the robot), seeds 1 and 2
#   experiments/dec22_goal180_angle_pc/launch_rl.sh alldirs         every direction, seeds 1 and 2
#   experiments/dec22_goal180_angle_pc/launch_rl.sh sector120_nohold   no hold reward, held 30 steps, any finger count, seed 1
#   experiments/dec22_goal180_angle_pc/launch_rl.sh alldirs_nohold     the same on every direction, seed 1
#   experiments/dec22_goal180_angle_pc/launch_rl.sh sector120_from_student   sector120 from the distilled student instead of the Play prior
#                                                  (critic and exploration noise from its teacher), seeds 1 and 2
#                                                  (--pc_freeze_norm: else the proprioception normaliser keeps moving while the actor is
#                                                  frozen, by up to 1 sd in 100 epochs, and the student stops folding: 460675 / 460676)
#   round 2 (tilt limit 30 deg: no progress pay while the stationary half is tilted; approach reward to the far edge, four fingers only):
#   experiments/dec22_goal180_angle_pc/launch_rl.sh sector120_tilt30_faredge_mean      progress on the pieces' mean angle, seeds 1 and 2
#   experiments/dec22_goal180_angle_pc/launch_rl.sh sector120_tilt30_faredge_lagging   progress on the lagging piece, seeds 1 and 2
#   CONTINUE=<epoch> SEEDS=<seed> RUN_DIR=<a run's folder> ... launch_rl.sh <run>    that run on from its newest full checkpoint to <epoch>
#   SMOKE=1 ... launch_rl.sh <run>      8 epochs at full size, no wandb, seed 1
set -euo pipefail
cd "$(dirname "$0")/../.."
SEEDS=${SEEDS:-1 2}
SIGMA=${SIGMA:-0.5}               # sector120_from_student: exploration noise, x the teacher's (at 1 the student folds 5 %, at 0.5 42 %: noise_probe.sh)
LR=${LR:-1e-6}                   # ... the actor's first learning rate after the warm-up, raised by the KL schedule
# ... the actor's own value head off (use_experimental_cv; the central critic does the work): it starts at random and shares the
# LSTM and MLP with the policy. Its loss (seed 1: 2.4, seed 2: 0.7) wrecked seed 1 at the unfreezing (460716; 460724 at LR 1e-6).
NOVALUE=${NOVALUE-++agent.params.config.use_experimental_cv=False}      # NOVALUE= : on, as seed 2 (460717) was trained
START=(--checkpoint outputs/intersect_start/rlDagger/play_pc_real_rl_from_dagger_ep55000_fp16.pth)
TEACHER_RUN=0_pxpool_split_d0d1_goal180_angle_continue_s2_460509
TEACHER=outputs/2026-12-22/11-47-01/$TEACHER_RUN/nn/periodic_${TEACHER_RUN}_ep_7200.pth
ALLDIRS=env.fold_pool.goal_task.sector_deg=360.0
ROUND2=(env.reward.progress_max_tilt_deg=30.0 env.reward.approach_target=far_edge)
case "${1:?sector120 | alldirs | sector120_nohold | alldirs_nohold | sector120_from_student}" in
    sector120_tilt30_faredge_mean) TAG=goal180_pcrl_split_sector120_tilt30_faredge_meanpieces EXTRA=("${ROUND2[@]}" env.reward.angle_pieces=mean) ;;
    sector120_tilt30_faredge_lagging) TAG=goal180_pcrl_split_sector120_tilt30_faredge_lagging EXTRA=("${ROUND2[@]}" env.reward.angle_pieces=lagging) ;;
    sector120) TAG=goal180_angle_pcrl_split_d0to4_sector120 EXTRA=() ;;
    alldirs) TAG=goal180_angle_pcrl_split_d0to4_alldirs EXTRA=($ALLDIRS) ;;
    sector120_nohold) TAG=goal180_angle_pcrl_split_sector120_nohold_30steps_anyfinger SEEDS=1 EXTRA=("${NOHOLD[@]}") ;;
    alldirs_nohold) TAG=goal180_angle_pcrl_split_alldirs_nohold_30steps_anyfinger SEEDS=1 EXTRA=($ALLDIRS "${NOHOLD[@]}") ;;
    sector120_from_student) TAG=goal180_angle_pcrl_split_d0to4_sector120_from_student_noise${SIGMA}${NOVALUE:+_novaluehead} EXTRA=(agent.params.config.learning_rate=$LR $NOVALUE)
        START=(--pc_init_student outputs/distill/goal180_angle_pc_s1_460623/student_last.pth --pc_init_sigma "$TEACHER" --pc_init_sigma_scale "$SIGMA" --critic_checkpoint "$TEACHER" --pc_freeze_norm) ;;
    *) echo "unknown run $1" >&2; exit 2 ;;
esac
FREEZE=50 WANDB=1 VIEWER=1 TIME=20:00:00
if [ -n "${CONTINUE:-}" ]; then        # the optimizer and critic come with a full checkpoint, so no warm-up
    LAST=$(ls -t "${RUN_DIR:?}"/nn/last_*.pth "$RUN_DIR"/nn/periodic_*.pth 2>/dev/null | head -1 || true); [ -n "$LAST" ] || { echo "no full checkpoint in $RUN_DIR" >&2; exit 2; }
    KEEP=(); [[ " ${START[*]} " == *" --pc_freeze_norm "* ]] && KEEP=(--pc_freeze_norm)
    START=(--checkpoint "$LAST" --checkpoint_load_mode resume "${KEEP[@]}") FREEZE=0 TAG=${TAG}_to$CONTINUE
    # The gate's stage is not in the checkpoint (the env saves no state): without this the gate starts at 12 cm again.
    STAGE=$(tail -1 "$RUN_DIR/shape_stats.jsonl" | grep -oP '"gate_stage": \K[0-9]+') && EXTRA+=(env.termination.gate_curriculum.start_stage=$STAGE)
    EXTRA+=(agent.params.config.max_epochs=$CONTINUE)
fi
if [ "${SMOKE:-0}" = 1 ]; then TAG=${TAG}_smoke SEEDS=1 FREEZE=3 WANDB=0 VIEWER=0 TIME=01:00:00; EXTRA+=(agent.params.config.max_epochs=8); fi
# WAIT [s]: the run folder is named by the second, so two jobs that start together would share it; each seed waits 40 s more.
WAIT=${WAIT:-0}
for seed in $SEEDS; do
    cluster/submit.sh --time=$TIME --no-requeue --job-name=px_train \
        "--exclude=bos14-node-[030,032,033,035,036,040,042,047,051,057,058,059,062,068,086,092,094,099,100,104,105,109,110,112,116,120,121,123]" \
        bash -c 'sleep "$0"; exec "$@"' $WAIT env SMOKE=0 WANDB=$WANDB VIEWER=$VIEWER RUN_TAG=$TAG experiments/train.sh --task Isaacsimenvs-RigidCloth-Direct-v0 \
        --experiment experiments/dec22_goal180_angle_pc/goal180_angle_pc_rl.yaml \
        "${START[@]}" \
        --pc_actor_freeze_epochs $FREEZE --shape_stats_every 25 agent.params.seed=$seed ${EXTRA[@]+"${EXTRA[@]}"}
    WAIT=$((WAIT + 40))
done
