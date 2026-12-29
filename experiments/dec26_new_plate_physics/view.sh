#!/bin/bash
# view.py for the two far_edge runs, each in its own training world, on one GPU: top2bottom on port 8080, all directions on 8081.
#   cluster/submit.sh --time=08:00:00 --job-name=newplates_viser experiments/dec26_new_plate_physics/view.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT=outputs/probe_attempts/viewer; mkdir -p $OUT
WS=""; for d in third_party/viser_websockets .venv_isaacsim/viser_overlay; do [ -d "$d/websockets" ] && { WS="$PWD/$d"; break; }; done
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$WS:$PWD${PYTHONPATH:+:$PYTHONPATH}"
menu() {   # <menu name> <glob of a checkpoint>: the newest that matches
    local c; c=$(ls -v $2 2>/dev/null | tail -1); [ -n "$c" ] && printf '"%s ep %s": %s\n' "$1" "$(grep -oP '_ep_\K[0-9]+(?=\.pth)' <<<"$c")" "$c"
}
{ menu "上->下 最新" "outputs/*/*/*_475998/nn/periodic_*.pth"; menu "上->下" "outputs/*/*/*_474414/nn/snap_*_ep_12000.pth"
  menu "上->下" "outputs/*/*/*_473053/nn/snap_*_ep_9000.pth"; } >$OUT/top2bottom.yml
{ menu "全方向 最新" "outputs/*/*/*_476033/nn/periodic_*.pth"; menu "全方向" "outputs/*/*/*_474438/nn/snap_*_ep_12000.pth"
  menu "全方向" "outputs/*/*/*_473062/nn/snap_*_ep_9000.pth"; } >$OUT/alldirs.yml
cat $OUT/top2bottom.yml $OUT/alldirs.yml
view() {   # <menu> <port>; the overrides: the training's values where the viewer's target sets its own
    .venv_isaacsim/bin/python experiments/dec26_new_plate_physics/view.py --headless rigidbody_flat --policies $OUT/$1.yml --start rand --port $2 --num_envs 15 \
        "env.fold_pool.shapes=[]" env.fold_pool.one_shape_per_env=true env.fold_pool.goal_task.mode=off env.cloth.keypoint_tolerance=0.004 env.termination.success_steps=30
}
echo "[viewer] $(hostname -s) $(hostname -I | awk '{print $1}')"
view top2bottom 8080 & sleep 60; view alldirs 8081 & wait
