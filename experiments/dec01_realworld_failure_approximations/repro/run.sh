#!/bin/bash
# Reproduce the Nov 30 real-world failures (bunching under the palm, corner / diagonal flips) on rigid plates, with
# the v18 random-flaps policy (ep4200, the finetune base). Same protocol as the v18 report's rigid evals (pinned 90 deg,
# 10 cm sheet, fold in place, sampled actions, surface metric) on:
#   box2       box2-top-both                    the simple hinge (baseline)
#   mesh       nmesh2-top-both                  16 triangles, every shared edge a crease, seams joined (loop joints)
#   meshcut    nmesh2-top-both + cut_seams      the same, CUT at its 5 seams: plates part and slide over each other
# Per condition: 100-episode eval + 2-episode render. On this node's GPU, PAR at a time.
cd /share/portal/kk837/task_curriculum_nov25; L=${LOG:-outputs/realworld_repro/run.log}
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games PINNED_YAW_DEG=90 RC_PLATE_BOX=1
PY=/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python
O=outputs/realworld_repro/evals; D=outputs/realworld_repro/renders; mkdir -p $O $D
CK=$PWD/outputs/material_finetune/2026-11-29_v18_2flaps/0_v18_2flaps/nn/snap_0_v18_2flaps_ep_4200.pth
BASEOV="env.fold_pool.goal_task.hold_limit_table=null env.fold_pool.goal_task.random_fold_only=true env.fold_pool.goal_task.fold_yaw_edges_deg=[-90.5,-89.5] env.fold_pool.length_range=[0.10,0.10] env.fold_pool.init_fold_prob=0.0 env.reward.distance_delta_rew_scale=0.0"
SURF="env.termination.success=surface env.termination.success_steps=10 env.termination.surface.ref_step=12 env.termination.surface.tolerance_frac=0.1 env.termination.surface.layered=true env.termination.surface.goal=analytic env.termination.max_in_place_dist=1.0e9"
ORD="env.termination.success=ordered_sym env.termination.ordered_tolerance=0.02 env.termination.success_steps=10"
CON=("box2|box2-top-both||simple hinge"
     "mesh|nmesh2-top-both||16-triangle mesh, seams joined"
     "meshcut|nmesh2-top-both|env.rigid_cloth.cut_seams=true|16-triangle mesh, cut at its seams")
jobs_=()
for c in "${CON[@]}"; do IFS='|' read C DS EX LAB <<< "$c"
  [ -n "${SEL:-}" ] && [[ " $SEL " != *" $C "* ]] && continue
  jobs_+=("export TMPDIR=/tmp/\${USER}_rwrepro_eval_$C; mkdir -p \$TMPDIR; $PY -m isaacsimenvs.scripts.evaluation.eval --task Isaacsimenvs-RigidCloth-Direct-v0 --checkpoint $CK --policy_config pretrained_policy/config.yaml --sapg_expl_coef 0 --max_steps 400 --success_tolerance 0.01 --num_assets_per_type 1 --single_variant --stochastic --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --num_envs 100 --seed 1 --out $O/randomflaps_on_${C}__n100__s1.json 'env.fold_pool.shapes=[$DS]' $BASEOV $SURF $EX > $O/randomflaps_on_$C.log 2>&1")
  jobs_+=("export TMPDIR=/tmp/\${USER}_rwrepro_rend_$C; mkdir -p \$TMPDIR; $PY experiments/nov27_controlled_evals/render_rigid_cloth.py --headless --enable_cameras --checkpoint $CK --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --episodes 2 --seed 1 --label 'v18 random flaps ep4200 · $LAB · 90 deg start' --out $D/randomflaps_on_$C 'env.fold_pool.shapes=[$DS]' $BASEOV $ORD $EX > $D/randomflaps_on_$C.log 2>&1 && LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 .venv/isaaclab3/bin/python experiments/nov27_controlled_evals/render_recording.py $D/randomflaps_on_$C >> $D/randomflaps_on_$C.log 2>&1")
done
echo "start $(date +%H:%M) on $(hostname -s): ${#jobs_[@]} jobs (${SEL:-all}), ${PAR:-3} at a time" >> $L
printf '%s\0' "${jobs_[@]}" | xargs -0 -P ${PAR:-3} -I{} bash -c '{}; echo "rc=$? $(date +%H:%M) :: $(echo "{}" | grep -oE "\-\-out [^ ]+" | tail -1)" >> '"$L"
echo "DONE $(date +%H:%M)" >> $L
