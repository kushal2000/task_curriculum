#!/bin/bash
# What surface_ordered rejects (2026-12-20): probe_ordered.py with each policy, actor frozen, success: surface,
# no airborne reset, the gate and off-table curricula at their loosest stage; 80 epochs on one GPU at 6144 envs.
#   cluster/submit.sh --partition=gpu_5090 --gres=gpu:1 --array=0-1 --time=01:30:00 --mem=80G --no-requeue \
#       --job-name=pc6_probe experiments/dec19_pc_6families/probe_ordered.sh
# Index 0: new (pc_6families_joint ep 3000), 1: old (pcrl_six_families_play_4gpu_s1 ep 4900).
# Per-episode records: outputs/probe_ordered/<policy>.jsonl. PROBE_DUMP=1 EPOCHS=25: also the particles of 300 surface
# folds in outputs/probe_ordered/<policy>_folds.pt.
source "$(dirname "$0")/../_common.sh" --task Isaacsimenvs-RigidCloth-Direct-v0
NEW=outputs/2026-12-19/18-31-37/0_pc_6families_joint/nn/last_0_pc_6families_joint_ep_3000_rew_337.9649.pth
OLD=/home/yiboc/mit/task_curriculum_cleanup/outputs/2026-12-02/07-02-58/0_pcrl_six_families_play_4gpu_s1/nn/snap_0_pcrl_six_families_play_4gpu_s1_ep_4900.pth
POLICIES=(new old); P=${POLICIES[$INDEX]}
[ "$P" = new ] && CKPT=$NEW || CKPT=$OLD
mkdir -p outputs/probe_ordered
export PROBE_OUT=$REPO/outputs/probe_ordered/$P${PROBE_DUMP:+_dump}.jsonl
[ -n "${PROBE_DUMP:-}" ] && export PROBE_DUMP=$REPO/outputs/probe_ordered/${P}_folds.pt
rm -f "$PROBE_OUT"
echo "[probe] $P: $CKPT"
exec "${PY[@]}" experiments/dec19_pc_6families/probe_ordered.py "${HEADLESS[@]}" \
    --task Isaacsimenvs-RigidCloth-Direct-v0 --agent rl_games_sapg_cfg_entry_point \
    --experiment experiments/dec19_pc_6families/pc_6families.yaml \
    --checkpoint "$CKPT" --checkpoint_load_mode weights --pc_actor_freeze_epochs 100000 \
    env.termination.success=surface env.termination.sheet_airborne_height=0.0 \
    env.termination.gate_curriculum.advance_rate=2.0 env.termination.off_table_curriculum.advance_rate=2.0 \
    agent.params.config.max_epochs=${EPOCHS:-80} agent.params.seed=1 "agent.params.config.name=0_pc6probe_$P${PROBE_DUMP:+_dump}"
