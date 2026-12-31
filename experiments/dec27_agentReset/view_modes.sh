#!/bin/bash
# view_modes.py for diag (port 8080) and strips (port 8081) side by side on one GPU. scratch: the run from scratch, its newest
# snapshot and earlier ones; prior: the newest snapshot of every run from the Play prior;
# agentReset: the two pinchHold runs next to the same runs without the reset bank (every start from home);
# split: the runs that started from the split policy, and that policy itself; pinchHold: the two pinchHold runs next to the old pinch reward runs.
#   cluster/submit.sh --time=08:00:00 --job-name=modes_viser experiments/dec27_agentReset/view_modes.sh scratch|prior|split|pinchHold|agentReset
set -uo pipefail
cd "$(dirname "$0")/../.."
BANK=experiments/dec22_reset_bank/bank
OUT=experiments/dec27_agentReset/results; mkdir -p $OUT
POLICIES=${1:?usage: view_modes.sh scratch|prior|split|pinchHold}
WS=""; for d in third_party/viser_websockets .venv_isaacsim/viser_overlay; do [ -d "$d/websockets" ] && { WS="$PWD/$d"; break; }; done
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$WS:$PWD${PYTHONPATH:+:$PYTHONPATH}"
menu() {   # <menu name> <job> <epoch, or "newest">
    local snap; [ "$3" = newest ] && snap=$(ls -v outputs/*/*/*_"$2"/nn/snap_*.pth | tail -1) || snap=$(ls outputs/*/*/*_"$2"/nn/snap_*_ep_"$3".pth)
    printf '"%s ep %s": %s\n' "$1" "$(sed 's/.*_ep_\([0-9]*\)\.pth/\1/' <<<"$snap")" "$snap"
}
case "$POLICIES" in
    scratch) for e in newest 4000 3000 2000 1000; do menu "从头" 473889 $e; done >$OUT/view_menu_diag.yml
             for e in newest 4000 3000 2000 1000; do menu "从头" 473888 $e; done >$OUT/view_menu_strips.yml ;;
    prior)   { menu "先固定+夹住奖励+moving_centre" 473891 newest; menu "先固定+夹住奖励" 473881 newest; menu "先固定" 473883 newest
               menu "逐步收紧+夹住奖励" 473885 newest; } >$OUT/view_menu_diag.yml
             { menu "先固定+夹住奖励+moving_centre" 473890 newest; menu "先固定+夹住奖励" 473880 newest; menu "先固定" 473882 newest
               menu "逐步收紧+夹住奖励" 473906 newest; menu "逐步收紧" 473886 newest; } >$OUT/view_menu_strips.yml ;;
    split)   SPLIT=460509   # dec21's goal180_angle seed 2, the policy these runs started from
             { menu "逐步收紧" 473879 newest; menu "起点策略（只学过 split）" $SPLIT 7200; } >$OUT/view_menu_diag.yml
             { menu "逐步收紧 seed 1" 473878 newest; menu "逐步收紧 seed 1" 473878 2300; menu "逐步收紧 seed 2" 475590 newest
               menu "逐步收紧+夹住奖励" 474751 newest; menu "起点策略（只学过 split）" $SPLIT 7200; } >$OUT/view_menu_strips.yml ;;
    pinchHold) { menu "pinchHold" 476210 newest; menu "pinchHold" 476210 3000; menu "旧 pinch reward" 473885 newest; menu "旧 pinch reward" 473885 4200; } >$OUT/view_menu_diag.yml
             { menu "pinchHold" 476170 newest; menu "pinchHold" 476170 3000; menu "旧 pinch reward" 473906 newest; menu "旧 pinch reward" 473906 4000; } >$OUT/view_menu_strips.yml ;;
    agentReset) { menu "只从 home" 476176 4000; menu "AgentReset" 476210 4000; menu "只从 home" 476176 3700; menu "AgentReset" 476210 3700; } >$OUT/view_menu_diag.yml
             { menu "只从 home" 476175 4000; menu "AgentReset" 476170 4000; menu "只从 home" 476175 3700; menu "AgentReset" 476170 3700; } >$OUT/view_menu_strips.yml ;;
    *) echo "[viewer] unknown policies $POLICIES (scratch, prior, split)" >&2; exit 2 ;;
esac
view() {   # <sheet> <port> <sheet overrides...>
    local sheet=$1 port=$2; shift 2
    # The last block: the training's values where the viewer's target sets its own.
    .venv_isaacsim/bin/python experiments/dec27_agentReset/view_modes.py --headless rigidbody_flat --policies $OUT/view_menu_$sheet.yml --start rand --port "$port" --num_envs 8 \
        --experiment experiments/dec27_agentReset/strips_diag_keypoint.yaml "$@" \
        env.fold_pool.one_shape_per_env=true env.fold_pool.goal_task.mode=off env.cloth.keypoint_tolerance=0.004 env.termination.success_steps=30 env.reward.pinch_rew=25.0 \
        env.reward.pinch_fingers=1   # the viewer calls thumb + one finger a pinch too (the training: two)
}
echo "[viewer] $(hostname -s) $(hostname -I | awk '{print $1}')"
view diag 8080 "env.fold_pool.shapes=[]" env.fold_pool.weights=null "env.fold_pool.families=[center_precise_diag]" "env.fold_pool.family_designs=[d1]" \
    "env.fold_pool.family_aspects=[1.0]" env.reset.bank.path=$BANK/center_precise_diag_d1.pt &
sleep 60
view strips 8081 "env.fold_pool.shapes=[strips_d2_a100]" env.reset.bank.path=$BANK/strips_d2.pt &
wait
