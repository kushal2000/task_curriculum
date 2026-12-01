#!/bin/bash
# One hypothesis about the real-world failures, at the rw1 geometry (denim 23 x 23 cm, 0.19 kg/m^2, 1 mm, c 20 mm,
# tau 0.2-0.3 s, pinned 90 deg), v18 random flaps ep4200: ONE eval startup with all of SHAPES (50 envs each, failure
# signature + stability) and then a 2-episode render per shape.   H=<name> SHAPES=a,b,c EX="<overrides>" bash hyp.sh
cd /share/portal/kk837/task_curriculum_nov25; O=outputs/realworld_repro/hyp/$H; mkdir -p $O; L=$O/run.log
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games PINNED_YAW_DEG=90 RC_PLATE_BOX=1
export TMPDIR=/tmp/${USER}_hyp_$H; mkdir -p $TMPDIR
PY=/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python
CK=${CK:-$PWD/outputs/material_finetune/2026-11-29_v18_2flaps/0_v18_2flaps/nn/snap_0_v18_2flaps_ep_4200.pth}
GEO=${GEO:-"env.fold_pool.length_range=[0.23,0.23] env.fold_pool.width_range=[0.23,0.23] env.fold_pool.thickness_range=[0.001,0.001] env.fold_pool.goal_task.fold_w_edges=[0.19,0.1901] env.fold_pool.goal_task.fold_tau_edges=[0.2,0.3] env.fold_pool.goal_task.fold_c_edges=[0.02,0.0202]"}
BASEOV="env.fold_pool.goal_task.hold_limit_table=null env.fold_pool.goal_task.random_fold_only=true env.fold_pool.goal_task.fold_yaw_edges_deg=[-90.5,-89.5] env.fold_pool.init_fold_prob=0.0 env.reward.distance_delta_rew_scale=0.0"
SURF="env.termination.success=surface env.termination.success_steps=10 env.termination.surface.ref_step=12 env.termination.surface.tolerance_frac=0.1 env.termination.surface.layered=true env.termination.surface.goal=analytic env.termination.max_in_place_dist=1.0e9"
ORD="env.termination.success=ordered_sym env.termination.ordered_tolerance=0.02 env.termination.success_steps=10"
NS=$(echo $SHAPES | tr ',' '\n' | wc -l)
echo "start $(date +%H:%M) $H: $SHAPES | $EX" >> $L
[ -n "${SKIP_EVAL:-}" ] || EVAL_SIGNATURE=1 EVAL_STABILITY=1 STAB_POP_MPS=5.0 $PY -m isaacsimenvs.scripts.evaluation.eval --task Isaacsimenvs-RigidCloth-Direct-v0 --checkpoint $CK --policy_config pretrained_policy/config.yaml --sapg_expl_coef 0 --max_steps 400 --success_tolerance 0.01 --num_assets_per_type 1 --single_variant --stochastic --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --num_envs $((${NPER:-50}*NS)) --seed 1 --out $O/eval__n$((${NPER:-50}*NS))__s1.json "env.fold_pool.shapes=[$SHAPES]" env.fold_pool.num_geometries=$NS $GEO $BASEOV $SURF $EX > $O/eval.log 2>&1
echo "eval rc=$? $(date +%H:%M)" >> $L
for DS in $(echo ${RENDER_SHAPES:-$SHAPES} | tr "," " "); do
  $PY experiments/nov27_controlled_evals/render_rigid_cloth.py --headless --enable_cameras --checkpoint $CK --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --episodes 2 --seed 1 --label "v18 random flaps · $H · $DS · rw1 denim 23 cm" --out $O/render_$DS "env.fold_pool.shapes=[$DS]" $GEO $BASEOV $ORD $EX > $O/render_$DS.log 2>&1 && LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 .venv/isaaclab3/bin/python experiments/nov27_controlled_evals/render_recording.py $O/render_$DS >> $O/render_$DS.log 2>&1
  echo "render $DS rc=$? $(date +%H:%M)" >> $L
done
echo "DONE $(date +%H:%M)" >> $L
