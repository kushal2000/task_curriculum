#!/bin/bash
#SBATCH --partition=portal
#SBATCH --exclude=portal-compute-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --chdir=/share/portal/kk837/task_curriculum_nov25
#SBATCH --output=/share/portal/kk837/task_curriculum_nov25/outputs/finetune_with_dr/slurm_%x_%A_%a.out
# One MP4 per goal_random bucket of a dec01_finetune_with_dr recipe: env 0 runs every bucket once, in turn, under the
# recipe's own DR, actions sampled (render_rigid_cloth.py --cycle_buckets), then the shared look (render_recording.py).
#   sbatch -J render_<policy>_<recipe> --array=0-11 experiments/dec01_finetune_with_dr/render_buckets.sbatch
# An array runs one bucket shard per task (task i of N=SHARDS, default 12: one bucket each), into <OUT>/shard_<i>/.
set -uo pipefail
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/rl_games" RC_PLATE_BOX=1
export TMPDIR=/tmp/${USER}_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}; mkdir -p "$TMPDIR"
RECIPE=${RECIPE:-experiments/dec01_finetune_with_dr/box2_10cm_pinned.yaml}
CKPT=${CKPT:-pretrained_policy/finetune_base/play_pc_real_rl_from_dagger_tol75_c_last_20261130_2228.pth}
I=${SLURM_ARRAY_TASK_ID:-0}; N=${SHARDS:-12}
OUT=${OUT:-outputs/finetune_with_dr/${SLURM_JOB_NAME}}/shard_$(printf %02d $I)
/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python experiments/nov27_controlled_evals/render_rigid_cloth.py \
  --headless --enable_cameras --checkpoint "$CKPT" --cycle_buckets --bucket_shard $I $N --seed ${SEED:-1} --keep_randomization --max_steps 12000 \
  --experiment "$RECIPE" --label "${LABEL:-Play policy, zero-shot}" --out "$OUT" \
  env.fold_pool.goal_task.hold_limit_table=null "$@"
echo "sim rc=$?"
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 .venv/isaaclab3/bin/python experiments/nov27_controlled_evals/render_recording.py "$OUT"
echo "render rc=$?"; ls "$OUT"
rm -rf "$TMPDIR"
