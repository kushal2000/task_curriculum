#!/bin/bash
#SBATCH --partition=portal
#SBATCH --exclude=portal-compute-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --chdir=/share/portal/kk837/task_curriculum_nov25
#SBATCH --output=/share/portal/kk837/task_curriculum_nov25/outputs/finetune_with_dr/slurm_%x_%j.out
# Zero-shot success of a point-cloud policy per goal_random bucket of a dec01_finetune_with_dr recipe, under the
# recipe's own DR, actions sampled (experiments/nov29_bucket_eval/bucket_eval.py). One sheet geometry: one env per
# bucket, EPS episodes each. No measured hold table yet: hold_limit_table=null (the analytic limit; folds not barred).
#   sbatch -J zeroshot_<policy>_<recipe> experiments/dec01_finetune_with_dr/zeroshot_bucket_eval.sbatch [overrides]
# Scores every bucket the recipe allows (fold and move); env.fold_pool.goal_task.random_fold_only=true or
# random_move_only=true for one case only.
set -uo pipefail
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games RC_PLATE_BOX=1
export TMPDIR=/tmp/${USER}_zeroshot_${SLURM_JOB_ID}; mkdir -p $TMPDIR
RECIPE=${RECIPE:-experiments/dec01_finetune_with_dr/box2_10cm_pinned.yaml}
CKPT=${CKPT:-pretrained_policy/finetune_base/play_pc_real_rl_from_dagger_tol75_c_last_20261130_2228.pth}
OUT=${OUT:-outputs/finetune_with_dr/${SLURM_JOB_NAME}}
/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python experiments/nov29_bucket_eval/bucket_eval.py --headless \
  --experiment "$RECIPE" --checkpoint "$CKPT" --shard 0 --num_shards 1 --geoms 1 --eps ${EPS:-10} \
  --num_envs ${NUM_ENVS:-64} --out "$OUT" env.fold_pool.goal_task.hold_limit_table=null "$@"
echo "rc=$?"; cat "$OUT/shard_0.json" 2>/dev/null
rm -rf $TMPDIR
