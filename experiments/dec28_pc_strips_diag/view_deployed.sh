#!/bin/bash
# The four point-cloud policies of the deployment folder in the browser, each on the sheets and hinges it was trained with, one GPU:
# split (two policies) on port 8080, diag on 8081, strips on 8082.
# ONLY=strips: that page alone (to restart it inside the running job). Its menu also has the newest snapshots of the five-design runs.
#   cluster/submit.sh --time=08:00:00 --job-name=pc_viser experiments/dec28_pc_strips_diag/view_deployed.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT=$PWD/experiments/dec28_pc_strips_diag/results; mkdir -p "$OUT"
PC=/home/yiboc/mit/task_curriculum_rigidPhysics/deploy/rigid2deform/policy/pc
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD/.venv_isaacsim/viser_overlay:$PWD${PYTHONPATH:+:$PYTHONPATH}"
menu() {   # <menu name> <folder/policy>: the loader wants the policy's .json as student_env.json beside it
    local d=$OUT/deployed/$(basename "$2"); mkdir -p "$d"
    cp "$PC/$2.pth" "$d/policy.pth"; cp "$PC/$2.json" "$d/student_env.json"      # copies: the loader follows links
    echo "\"$1\": $d/policy.pth"
}
{ menu "split 上->下（只练 90° ± 60°）" stage8_newPlates/pc_fromPlay_newPlates_split_top2bottom
  menu "split 四个方向" stage8_newPlates/pc_fromPlay_newPlates_split_alldirs; } >"$OUT/view_deployed_split.yml"
menu "diag（只练 d1）" stage9_strips_diag_pinch/pc_diag_pinch_ep2500 >"$OUT/view_deployed_diag.yml"
{ menu "strips（只练 8 条）" stage9_strips_diag_pinch/pc_strips_pinch_ep1500
  for r in 1:478032 2:478033; do
      ck=$(ls -v outputs/2026-12-29/*/*_${r#*:}/nn/snap_*_ep_*.pth | tail -1); echo "\"五种设计 seed ${r%:*}, ep $(grep -oP '_ep_\K[0-9]+(?=\.pth)' <<<"$ck")\": $PWD/$ck"
  done; } >"$OUT/view_deployed_strips.yml"
view() {   # <name> <port> <family> <recipe> [overrides]
    local name=$1 port=$2 family=$3 recipe=$4; shift 4
    .venv_isaacsim/bin/python experiments/dec28_pc_strips_diag/view.py --headless rigidbody_flat --policies "$OUT/view_deployed_$name.yml" --start rand \
        --port "$port" --num_envs 25 --experiment "$recipe" "env.fold_pool.shapes=[]" env.fold_pool.weights=null "env.fold_pool.families=[$family]" \
        env.fold_pool.family_designs=null env.fold_pool.one_shape_per_env=true env.fold_pool.goal_task.mode=off \
        env.cloth.keypoint_tolerance=0.004 env.termination.success_steps=30 env.reward.pinch_fingers=1 "$@"
}
echo "[viewer] $(hostname -s) $(hostname -I | awk '{print $1}')"
PINCH=experiments/dec28_pc_strips_diag/strips_diag_pc.yaml
split() { VIEW_DIRECTION=90 VIEW_SLIDE=12 view split 8080 split experiments/dec26_new_plate_physics/split_goal180_pcrl_newplates.yaml \
    env.fold_pool.goal_task.sector_deg=360.0 env.multi_finger.hold_fingers=0; }
diag() { VIEW_DESIGN=d1 view diag 8081 center_precise_diag $PINCH; }
strips() { VIEW_DESIGN=d2 view strips 8082 strips $PINCH; }
if [ -n "${ONLY:-}" ]; then $ONLY; exit; fi
split & sleep 60
diag & sleep 60
strips &
wait
