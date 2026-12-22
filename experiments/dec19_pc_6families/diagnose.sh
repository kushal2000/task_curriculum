#!/bin/bash
# Why the six-families runs fold so little (2026-12-20): two policies x the two changed criteria, measured as the
# training measures them (shape_stats.jsonl, the SAPG blocks as in training), the actor frozen for the whole run.
#
#   cluster/submit.sh --partition=gpu_5090 --gres=gpu:1 --array=0-7 --time=02:00:00 --mem=80G --no-requeue \
#       --job-name=pc6_diag experiments/dec19_pc_6families/diagnose.sh
#
# Index = policy * 4 + success * 2 + airborne:
#   policy    new  pc_6families_joint last ep 3000 (trained with surface_ordered + airborne reset)
#             old  pcrl_six_families_play_4gpu_s1 snap ep 4900 (12-02, same prior, trained with surface + no reset)
#   success   surface_ordered | surface (layered, the 12-02 criterion)
#   airborne  0.01 (reset once the sheet leaves the table) | 0.0 (off)
# The gate and off-table curricula stay at their loosest stage (advance_rate 2: never advances). 200 epochs on one
# GPU at 6144 envs; read epochs 50-200 per family (famrates.py of the session, or the README's numbers).
cd "$(dirname "$0")/../.."
I=${SLURM_ARRAY_TASK_ID:?submit as an array 0-7}
NEW=outputs/2026-12-19/18-31-37/0_pc_6families_joint/nn/last_0_pc_6families_joint_ep_3000_rew_337.9649.pth
OLD=/home/yiboc/mit/task_curriculum_cleanup/outputs/2026-12-02/07-02-58/0_pcrl_six_families_play_4gpu_s1/nn/snap_0_pcrl_six_families_play_4gpu_s1_ep_4900.pth
POLICIES=(new old); SUCCESS=(surface_ordered surface); AIRBORNE=(0.01 0.0)
P=${POLICIES[I / 4]}; S=${SUCCESS[I / 2 % 2]}; A=${AIRBORNE[I % 2]}
[ "$P" = new ] && CKPT=$NEW || CKPT=$OLD
AIR_NAME=reset; [ "$A" = 0.0 ] && AIR_NAME=noreset
NAME=0_pc6diag_${P}_${S}_${AIR_NAME}
echo "[diag] $NAME: $CKPT"
WANDB=0 VIEWER=0 exec experiments/train.sh --task Isaacsimenvs-RigidCloth-Direct-v0 \
    --experiment experiments/dec19_pc_6families/pc_6families.yaml \
    --checkpoint "$CKPT" --checkpoint_load_mode weights --pc_actor_freeze_epochs 100000 --shape_stats_every 25 \
    env.termination.success=$S env.termination.sheet_airborne_height=$A \
    env.termination.gate_curriculum.advance_rate=2.0 env.termination.off_table_curriculum.advance_rate=2.0 \
    agent.params.config.max_epochs=200 agent.params.seed=1 "agent.params.config.name=$NAME"
