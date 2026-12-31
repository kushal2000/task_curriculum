#!/bin/bash
# Live viewer of this study's two policies (dec27_agentReset/view_modes.py) on port 8080: policy, start, fold direction, sheet size, allowed slide.
#   cluster/submit.sh --time=08:00:00 --job-name=split_viser experiments/dec28_split_agentReset/view.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
MENU=experiments/dec28_split_agentReset/results/view_menu.yml
WS=""; for d in third_party/viser_websockets .venv_isaacsim/viser_overlay; do [ -d "$d/websockets" ] && { WS="$PWD/$d"; break; }; done
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$WS:$PWD${PYTHONPATH:+:$PYTHONPATH}"
newest() { ls -v outputs/*/*/*_"$1"/nn/snap_*.pth | tail -1; }
for epoch in newest 4000; do
    for run in "AgentReset 476141" "只从 home 476142"; do
        job=${run##* }
        [ $epoch = newest ] && snap=$(newest $job) || snap=$(ls outputs/*/*/*_$job/nn/snap_*_ep_$epoch.pth)
        printf '"%s ep %s": %s\n' "${run% *}" "$(sed 's/.*_ep_\([0-9]*\)\.pth/\1/' <<<"$snap")" "$snap"
    done
done >$MENU
echo "[viewer] $(hostname -s) $(hostname -I | awk '{print $1}')"
# The overrides: the training's values where the viewer's target sets its own.
exec .venv_isaacsim/bin/python experiments/dec27_agentReset/view_modes.py --headless rigidbody_flat --policies $MENU --start rand --port 8080 --num_envs 8 \
    --experiment experiments/dec28_split_agentReset/keypoint_split.yaml "env.fold_pool.shapes=[split_d0_a100]" \
    env.fold_pool.one_shape_per_env=true env.fold_pool.goal_task.mode=off env.cloth.keypoint_tolerance=0.004 env.termination.success_steps=30 env.reward.pinch_rew=25.0 \
    env.reward.pinch_fingers=1   # the viewer calls thumb + one finger a pinch too (the training: two)
