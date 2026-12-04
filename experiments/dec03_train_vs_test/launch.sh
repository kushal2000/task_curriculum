#!/bin/bash
# Train-vs-test curves for the v14 -> v18 lineage (2026-12-03). Pinned yaw-90 start, sampled actions, everywhere.
# Left (train): rigid-body cloth, each branch on its own locked design set, the same 10 sheets (index 0000..0900 step 100,
#   shared across sets) x 10 episodes = 100 episodes; success = training criterion (ordered_sym, 20 mm, held 10 steps).
#   Shared v14 stage checkpoints are evaluated on all three sets.
# Right (test): VBD handkerchief (eval/handkerchief.yaml), 20 episodes, success = fold within 1 cm, held.
# Checkpoints every 800 epochs. Outputs: outputs/controlled_evals/traintest/.
cd /share/portal/kk837/task_curriculum_nov25
MF=outputs/material_finetune; O=outputs/controlled_evals/traintest; mkdir -p $O
V14B=$MF/2026-11-28_material_finetune_4gpu_v14b_box2_foldmove_384buckets_tol20mm/0_material_finetune_4gpu_v14b_box2_foldmove_384buckets_tol20mm/nn/snap_0_material_finetune_4gpu_v14b_box2_foldmove_384buckets_tol20mm_ep_
V14R=$MF/2026-11-29_material_finetune_4gpu_v14bR_box2_foldmove_384buckets_tol20mm/0_material_finetune_4gpu_v14bR_box2_foldmove_384buckets_tol20mm/nn/snap_0_material_finetune_4gpu_v14bR_box2_foldmove_384buckets_tol20mm_ep_
declare -A SET=([simple]=box2_1000_locked [2vertical]=2strips_any_1000_locked [2flaps]=2flaps_any_1000_locked)
CK=()   # name|path|sets
for e in 800; do CK+=("v14b_ep$e|${V14B}$e.pth|simple 2vertical 2flaps"); done
for e in 1600 2400 3200 4000; do CK+=("v14bR_ep$e|${V14R}$e.pth|simple 2vertical 2flaps"); done
for a in simple 2vertical 2flaps; do for e in 800 1600 2400 3200 4000 4800; do
  CK+=("v18_${a}_ep$e|$MF/2026-11-29_v18_$a/0_v18_$a/nn/snap_0_v18_${a}_ep_$e.pth|$a"); done; done
COMMON='export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games PINNED_YAW_DEG=90 RC_PLATE_BOX=1; export TMPDIR=/tmp/${USER}_${SLURM_JOB_ID}; mkdir -p $TMPDIR'
for c in "${CK[@]}"; do IFS='|' read -r N P SETS <<<"$c"; [ -f "$P" ] || { echo "MISSING $P"; continue; }
  for a in $SETS; do S=${SET[$a]}; OUT=$O/rigid_${a}/${N}__n100__s1.json; mkdir -p $O/rigid_${a}; [ -s $OUT ] && continue
    SH=$(for i in 0 1 2 3 4 5 6 7 8 9; do printf "%s_%04d-top-both," $S $((i*100)); done); SH=${SH%,}
    DB=$([ $a = simple ] && echo "" || echo "env.fold_pool.goal_task.design_buckets=[own]")
    sbatch --parsable -J traintest_rigid_${a}set_pinned90_${N} -p portal --exclude=portal-compute-01 --gres=gpu:1 -c 4 --mem=40G -t 1:30:00 \
      -o $O/rigid_${a}/slurm_%x_%j.out --chdir=$PWD --wrap "$COMMON; /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.scripts.evaluation.eval --task Isaacsimenvs-RigidCloth-Direct-v0 --checkpoint $P --policy_config pretrained_policy/config.yaml --sapg_expl_coef 0 --max_steps 400 --success_tolerance 0.01 --num_assets_per_type 1 --stochastic --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --num_envs 100 --seed 1 --out $OUT 'env.fold_pool.shapes=[$SH]' env.fold_pool.goal_task.hold_limit_table=null env.fold_pool.goal_task.random_fold_only=true env.fold_pool.goal_task.fold_yaw_edges_deg=[-90.5,-89.5] env.fold_pool.init_fold_prob=0.0 env.reward.distance_delta_rew_scale=0.0 env.termination.success=ordered_sym env.termination.ordered_tolerance=0.02 env.termination.success_steps=10 $DB; rm -rf \$TMPDIR"
  done
  [ -s outputs/controlled_evals/eval_pinned_handkerchief_traintest_yaw90/${N}__n20__s1.json ] && continue
  CKPT=$P CKPT_NAME=$N EVAL_TAG=traintest sbatch --parsable --array=0 -J traintest_vbd_handkerchief_pinned90_${N} \
    --export=ALL,CKPT=$P,CKPT_NAME=$N,EVAL_TAG=traintest experiments/nov27_controlled_evals/eval_pinned_handkerchief.sbatch
done
