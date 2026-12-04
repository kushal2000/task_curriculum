#!/bin/bash
# Dense train-vs-test sweep (2026-12-04): every 200 epochs over the whole lineage.
#   Shared stage: v14b ep200..1200, v14bR ep1400..4000 (rigid: on all three locked sets).
#   Arms: v18_{simple,2vertical,2flaps} ep200..4800 (rigid: own set).
#   VBD: handkerchief, Aitken coupler (protocol default), 3 coupler iterations, 100 episodes.
#   Rigid: as launch.sh (10 shared sheets x 10 episodes, ordered_sym 2 cm held 10 steps), pinned yaw 90.
# Skips anything already evaluated.
cd /share/portal/kk837/task_curriculum_nov25
MF=outputs/material_finetune; O=outputs/controlled_evals/traintest; VO=outputs/controlled_evals/eval_pinned_handkerchief_aitken3it_n100_yaw90
D14B=$MF/2026-11-28_material_finetune_4gpu_v14b_box2_foldmove_384buckets_tol20mm/0_material_finetune_4gpu_v14b_box2_foldmove_384buckets_tol20mm/nn
D14R=$MF/2026-11-29_material_finetune_4gpu_v14bR_box2_foldmove_384buckets_tol20mm/0_material_finetune_4gpu_v14bR_box2_foldmove_384buckets_tol20mm/nn
ck() { ls $1/snap_*_ep_$2.pth $1/periodic_*_ep_$2.pth 2>/dev/null | head -1; }
declare -A SET=([simple]=box2_1000_locked [2vertical]=2strips_any_1000_locked [2flaps]=2flaps_any_1000_locked)
CK=()
for e in 200 400 600 800 1000 1200; do CK+=("v14b_ep$e|$(ck $D14B $e)|simple 2vertical 2flaps"); done
for e in $(seq 1400 200 4000); do CK+=("v14bR_ep$e|$(ck $D14R $e)|simple 2vertical 2flaps"); done
for a in simple 2vertical 2flaps; do for e in $(seq 200 200 4800); do CK+=("v18_${a}_ep$e|$(ck $MF/2026-11-29_v18_$a/0_v18_$a/nn $e)|$a"); done; done
COMMON='export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games PINNED_YAW_DEG=90 RC_PLATE_BOX=1; export TMPDIR=/tmp/${USER}_${SLURM_JOB_ID}; mkdir -p $TMPDIR'
nr=0; nv=0
for c in "${CK[@]}"; do IFS='|' read -r N P SETS <<<"$c"; [ -n "$P" ] && [ -f "$P" ] || { echo "MISSING $N"; continue; }
  for a in $SETS; do S=${SET[$a]}; OUT=$O/rigid_${a}/${N}__n100__s1.json; mkdir -p $O/rigid_${a}; [ -s $OUT ] && continue
    SH=$(for i in 0 1 2 3 4 5 6 7 8 9; do printf "%s_%04d-top-both," $S $((i*100)); done); SH=${SH%,}
    DB=$([ $a = simple ] && echo "" || echo "env.fold_pool.goal_task.design_buckets=[own]")
    sbatch --parsable -J traintest_rigid_${a}set_pinned90_${N} -p portal --exclude=portal-compute-01 --gres=gpu:1 -c 4 --mem=40G -t 1:30:00 \
      -o $O/rigid_${a}/slurm_%x_%j.out --chdir=$PWD --wrap "$COMMON; /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.scripts.evaluation.eval --task Isaacsimenvs-RigidCloth-Direct-v0 --checkpoint $P --policy_config pretrained_policy/config.yaml --sapg_expl_coef 0 --max_steps 400 --success_tolerance 0.01 --num_assets_per_type 1 --stochastic --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --num_envs 100 --seed 1 --out $OUT 'env.fold_pool.shapes=[$SH]' env.fold_pool.goal_task.hold_limit_table=null env.fold_pool.goal_task.random_fold_only=true env.fold_pool.goal_task.fold_yaw_edges_deg=[-90.5,-89.5] env.fold_pool.init_fold_prob=0.0 env.reward.distance_delta_rew_scale=0.0 env.termination.success=ordered_sym env.termination.ordered_tolerance=0.02 env.termination.success_steps=10 $DB; rm -rf \$TMPDIR" >/dev/null && nr=$((nr+1))
  done
  [ -s $VO/${N}__n100__s1.json ] && continue
  sbatch --parsable --array=0 -J vbd_handkerchief_aitken3it_100eps_dense_$N --export=ALL,CKPT=$P,CKPT_NAME=$N,EVAL_TAG=aitken3it_n100,NUM_ENVS=100 \
    experiments/nov27_controlled_evals/eval_pinned_handkerchief.sbatch >/dev/null && nv=$((nv+1))
done
echo "launched rigid $nr, vbd $nv"
