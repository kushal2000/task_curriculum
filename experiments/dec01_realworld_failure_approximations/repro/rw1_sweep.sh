#!/bin/bash
# rw1 (Nov 30 16:17:48, denim 23 x 23 cm, 10 g = 0.19 kg/m^2, pinned 90 deg yaw) on rigid plates: which designs and
# materials reproduce its failure (palm drags the near half, sheet bunches and slides, corner flips diagonally)?
# v18 random flaps ep4200, 50 envs per cell, fold in place, sampled actions, EVAL_SIGNATURE=1 (drag, footprint, lift).
#   design x bending length c (10 / 20 / 35 mm); w 0.19 kg/m^2, tau 0.2-0.3 s, slab 1 mm; frictions: training DR.
cd /share/portal/kk837/task_curriculum_nov25; L=outputs/realworld_repro/rw1_sweep.log
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games PINNED_YAW_DEG=90 RC_PLATE_BOX=1 EVAL_SIGNATURE=1 EVAL_STABILITY=1 STAB_POP_MPS=5.0
PY=/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python; O=outputs/realworld_repro/rw1_sweep; mkdir -p $O
CK=$PWD/outputs/material_finetune/2026-11-29_v18_2flaps/0_v18_2flaps/nn/snap_0_v18_2flaps_ep_4200.pth
GEO="env.fold_pool.length_range=[0.23,0.23] env.fold_pool.width_range=[0.23,0.23] env.fold_pool.thickness_range=[0.001,0.001]"
MAT="env.fold_pool.goal_task.fold_w_edges=[0.19,0.1901] env.fold_pool.goal_task.fold_tau_edges=[0.2,0.3]"
BASEOV="env.fold_pool.goal_task.hold_limit_table=null env.fold_pool.goal_task.random_fold_only=true env.fold_pool.goal_task.fold_yaw_edges_deg=[-90.5,-89.5] env.fold_pool.init_fold_prob=0.0 env.reward.distance_delta_rew_scale=0.0"
SURF="env.termination.success=surface env.termination.success_steps=10 env.termination.surface.ref_step=12 env.termination.surface.tolerance_frac=0.1 env.termination.surface.layered=true env.termination.surface.goal=analytic env.termination.max_in_place_dist=1.0e9"
DES=("box2|box2-top-both|" "vertical|2strips_any_1000_locked_0007-top-both|" "randomflaps|2flaps_any_1000_locked_0007-top-both|"
     "mesh|nmesh2-top-both|env.physx_chain.slat_max_depenetration_velocity=0.3")
jobs_=()
for d in "${DES[@]}"; do IFS='|' read DN DS EX <<< "$d"
  for c in 10 20 35; do C="${DN}_c${c}"; c1=$(python3 -c "print($c/1000)"); c2=$(python3 -c "print($c*1.01/1000)")
    jobs_+=("export TMPDIR=/tmp/\${USER}_rw1_$C; mkdir -p \$TMPDIR; $PY -m isaacsimenvs.scripts.evaluation.eval --task Isaacsimenvs-RigidCloth-Direct-v0 --checkpoint $CK --policy_config pretrained_policy/config.yaml --sapg_expl_coef 0 --max_steps 400 --success_tolerance 0.01 --num_assets_per_type 1 --single_variant --stochastic --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --num_envs 50 --seed 1 --out $O/${C}__n50__s1.json 'env.fold_pool.shapes=[$DS]' $GEO $MAT env.fold_pool.goal_task.fold_c_edges=[$c1,$c2] $BASEOV $SURF $EX > $O/$C.log 2>&1")
  done
done
echo "start $(date +%H:%M): ${#jobs_[@]} jobs" >> $L
printf '%s\0' "${jobs_[@]}" | xargs -0 -P ${PAR:-3} -I{} bash -c '{}; echo "rc=$? $(date +%H:%M) :: $(echo "{}" | grep -oE "\-\-out [^ ]+")" >> '"$L"
echo "DONE $(date +%H:%M)" >> $L
