#!/bin/bash
# The RL runs in the browser, in the evaluation's world (from home, 6 cm gate, point-cloud DR), on all five designs of the family:
# diag on port 8080, strips on 8081, one GPU.
#   cluster/submit.sh --time=08:00:00 --job-name=pc_viser experiments/dec28_pc_strips_diag/view.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT=experiments/dec28_pc_strips_diag/results; mkdir -p $OUT
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD/.venv_isaacsim/viser_overlay:$PWD${PYTHONPATH:+:$PYTHONPATH}"
menu() { echo "\"$1, ep $3\": $(compgen -G "outputs/*/*/*_$2/nn/snap_*_ep_$3.pth")"; }      # <menu name> <job> <epoch>
{ menu "diag 只练 d1" 476579 2500; menu "diag 只练 d1" 476579 3000; menu "diag 练 5 种设计" 477126 2000; } >$OUT/view_diag.yml
{ menu "strips 只练 8 块（滑动收到 2 cm）" 477398 1250; menu "strips 只练 8 块（滑动收到 4 cm）" 477594 500; } >$OUT/view_strips.yml
view() {   # <name> <port> <family>
    .venv_isaacsim/bin/python experiments/dec28_pc_strips_diag/view.py --headless rigidbody_flat --policies "$OUT/view_$1.yml" --start rand \
        --port "$2" --num_envs 25 --experiment experiments/dec28_pc_strips_diag/strips_diag_pc.yaml \
        "env.fold_pool.shapes=[]" env.fold_pool.weights=null "env.fold_pool.families=[$3]" env.fold_pool.family_designs=null \
        env.fold_pool.one_shape_per_env=true env.fold_pool.goal_task.mode=off env.cloth.keypoint_tolerance=0.004 env.termination.success_steps=30 env.reward.pinch_fingers=1   # the viewer calls thumb + one finger a pinch
}
echo "[viewer] $(hostname -s) $(hostname -I | awk '{print $1}')"
cat $OUT/view_diag.yml $OUT/view_strips.yml
view diag 8080 center_precise_diag &
sleep 60
view strips 8081 strips &
wait
