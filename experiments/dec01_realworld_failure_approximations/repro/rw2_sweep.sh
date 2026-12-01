#!/bin/bash
# rw2 (Nov 30 16:20:00): a 25 x 25 cm terry towel folded in half = 12.5 x 25 cm, 25 g (2 layers: 0.8 kg/m^2 as one sheet),
# pinned 90 deg. Its failure: the hand folds the near end over, then pinches the thick stack and LIFTS the towel off.
# v18 random flaps ep4200, 50 envs per cell, fold in place, sampled actions, EVAL_SIGNATURE=1 (drag, footprint, lift).
#   design x slab (3 / 6 / 9 mm) x bending length c (20 / 40 mm); w 0.8 kg/m^2, tau 0.2-0.3 s; training friction DR.
cd /share/portal/kk837/task_curriculum_nov25; L=outputs/realworld_repro/rw2_sweep.log
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games PINNED_YAW_DEG=90 RC_PLATE_BOX=1 EVAL_SIGNATURE=1 EVAL_STABILITY=1 STAB_POP_MPS=5.0
PY=/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python; O=outputs/realworld_repro/rw2_sweep; mkdir -p $O
CK=$PWD/outputs/material_finetune/2026-11-29_v18_2flaps/0_v18_2flaps/nn/snap_0_v18_2flaps_ep_4200.pth
GEO="env.fold_pool.length_range=[0.25,0.25] env.fold_pool.width_range=[0.125,0.125]"
MAT="env.fold_pool.goal_task.fold_w_edges=[0.8,0.801] env.fold_pool.goal_task.fold_tau_edges=[0.2,0.3]"
BASEOV="env.fold_pool.goal_task.hold_limit_table=null env.fold_pool.goal_task.random_fold_only=true env.fold_pool.goal_task.fold_yaw_edges_deg=[-90.5,-89.5] env.fold_pool.init_fold_prob=0.0 env.reward.distance_delta_rew_scale=0.0"
SURF="env.termination.success=surface env.termination.success_steps=10 env.termination.surface.ref_step=12 env.termination.surface.tolerance_frac=0.1 env.termination.surface.layered=true env.termination.surface.goal=analytic env.termination.max_in_place_dist=1.0e9"
DES=("box2|box2-top-both|" "vertical|2strips_any_1000_locked_0007-top-both|" "randomflaps|2flaps_any_1000_locked_0007-top-both|"
     "mesh|nmesh2-top-both|env.physx_chain.slat_max_depenetration_velocity=0.3")
jobs_=()
for d in "${DES[@]}"; do IFS='|' read DN DS EX <<< "$d"
  for t in 3 6 9; do for c in 20 40; do C="${DN}_slab${t}_c${c}"; c1=$(python3 -c "print($c/1000)"); c2=$(python3 -c "print($c*1.01/1000)"); t1=$(python3 -c "print($t/1000)")
    jobs_+=("export TMPDIR=/tmp/\${USER}_rw2_$C; mkdir -p \$TMPDIR; $PY -m isaacsimenvs.scripts.evaluation.eval --task Isaacsimenvs-RigidCloth-Direct-v0 --checkpoint $CK --policy_config pretrained_policy/config.yaml --sapg_expl_coef 0 --max_steps 400 --success_tolerance 0.01 --num_assets_per_type 1 --single_variant --stochastic --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --num_envs 50 --seed 1 --out $O/${C}__n50__s1.json 'env.fold_pool.shapes=[$DS]' $GEO env.fold_pool.thickness_range=[$t1,$t1] $MAT env.fold_pool.goal_task.fold_c_edges=[$c1,$c2] $BASEOV $SURF $EX > $O/$C.log 2>&1")
  done
  done
done
# ONLY: a regex of cell names to run (e.g. one cell per Slurm job)
if [ -n "${ONLY:-}" ]; then k=(); for j in "${jobs_[@]}"; do [[ "$j" =~ /(${ONLY})__n50 ]] && k+=("$j"); done; jobs_=("${k[@]}"); fi
echo "start $(date +%H:%M): ${#jobs_[@]} jobs" >> $L
printf '%s\0' "${jobs_[@]}" | xargs -0 -P ${PAR:-3} -I{} bash -c '{}; echo "rc=$? $(date +%H:%M) :: $(echo "{}" | grep -oE "\-\-out [^ ]+")" >> '"$L"
echo "DONE $(date +%H:%M)" >> $L
