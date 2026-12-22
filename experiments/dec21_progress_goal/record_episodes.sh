#!/bin/bash
# record_episodes.py on one checkpoint, actor frozen: env TAG=<name> CKPT=<pth> EXTRA=".." experiments/dec21_progress_goal/record_episodes.sh
source "$(dirname "$0")/../_common.sh" --task Isaacsimenvs-RigidCloth-Direct-v0
mkdir -p outputs/probe_attempts
export REC_OUT=$REPO/outputs/probe_attempts/video/${TAG:?}; rm -rf "$REC_OUT"
exec "${PY[@]}" experiments/dec21_progress_goal/record_episodes.py "${HEADLESS[@]}" \
    --task Isaacsimenvs-RigidCloth-Direct-v0 --agent rl_games_sapg_cfg_entry_point \
    --experiment experiments/dec20_pc_6families/pc_6families.yaml \
    --checkpoint "${CKPT:?}" --checkpoint_load_mode weights --pc_actor_freeze_epochs 100000 \
    "env.fold_pool.families=[box2,split]" env.reward.fold_progress=angle env.reward.progress_max_tilt_deg=30.0 \
    env.termination.gate_curriculum.advance_rate=2.0 env.termination.off_table_curriculum.advance_rate=2.0 \
    env.scene.num_envs=6144 agent.params.config.minibatch_size=6144 agent.params.config.central_value_config.minibatch_size=6144 \
    agent.params.config.expl_coef_block_size=1024 agent.params.config.max_epochs=${EPOCHS:-45} agent.params.seed=7 \
    "agent.params.config.name=0_record_episodes_$TAG" ${EXTRA:-}
