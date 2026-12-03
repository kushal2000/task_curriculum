#!/bin/bash
#SBATCH --job-name=fig1_vbd
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --array=0-3
#SBATCH --output=outputs/figures/fig1_teaser/slurm_vbd_%A_%a.out
# Figure 1: VBD (Newton) recordings of one policy folding four fabrics, one pinned heading each.
#   CKPT=<.pth> TAG=<name> sbatch figures/fig1_teaser/record_vbd.sbatch   (from the repo root)
# -> outputs/figures/fig1_teaser/<TAG>/<fabric>_yaw<deg>/vbd_seed*_env*_<outcome>.npz (render_vbd.py --record, no video)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
F=(denim towel cotton napkin); Y=(180 0 270 90)
FAB=${F[$SLURM_ARRAY_TASK_ID]}; export PINNED_YAW_DEG=${Y[$SLURM_ARRAY_TASK_ID]}
CKPT=${CKPT:?CKPT=<checkpoint>}; TAG=${TAG:-$(basename "$(dirname "$CKPT")")}
OUT=outputs/figures/fig1_teaser/$TAG/${FAB}_yaw$PINNED_YAW_DEG; mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TORCHDYNAMO_DISABLE=1 PYGLET_HEADLESS=1
[[ -d /orcd/scratch/orcd/011/hglin/isaac_assets/6.1/Isaac ]] && export ISAACSIM_ASSET_ROOT=/orcd/scratch/orcd/011/hglin/isaac_assets/6.1
export PYTHONPATH="$PWD:$PWD/rl_games${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR=/tmp/${USER}_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p "$TMPDIR"
echo "[fig1] node $(hostname -s) $FAB yaw $PINNED_YAW_DEG ckpt $CKPT -> $OUT"
experiments/newton_py experiments/nov25_better_rigidcloth/eval/render_vbd.py \
    --checkpoint "$CKPT" --protocol isaacsimenvs/tasks/cloth/config/eval/fabric/$FAB.yaml \
    --num_envs ${NUM_ENVS:-8} --seed ${SEED:-1} --stochastic --record --no_video --max_steps ${MAX_STEPS:-600} \
    --label "$FAB" --out "$OUT" env.obs.pointcloud.compile_pointnet=false "$@" 2>&1 \
    | grep -vE "libstdc|^Module |took [0-9.]+ ms" | tail -40
ls -la "$OUT"
