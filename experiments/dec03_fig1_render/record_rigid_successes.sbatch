#!/bin/bash
#SBATCH --job-name=record_success
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=outputs/renders/record_success_%j.out
# MP4s of SUCCESSFUL episodes of a finetune checkpoint on the y-cut sets (flaps_finetune rules):
#   CKPT=<.pth> sbatch experiments/dec03_fig1_render/record_rigid_successes.sbatch   (from the repo root)
# 1. record (Isaac Sim container): record_rigid_successes.py, many envs, no camera
# 2. preview MP4 (Newton venv, EGL): experiments/nov27_controlled_evals/render_recording.py (flat colours);
#    stills for the figure: make_spec.py + render_blender.py
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
CKPT=${CKPT:?CKPT=<checkpoint>}
TAG=${TAG:-$(basename "$(dirname "$CKPT")")}
OUT=outputs/renders/success_${TAG}
SIF=/orcd/scratch/orcd/011/hglin/containers/isaac-sim_5.1.0.sif
module load apptainer/1.5.2 2>/dev/null || true
export APPTAINER_TMPDIR=/orcd/scratch/orcd/011/hglin/apptainer_tmp APPTAINER_CACHEDIR=/orcd/scratch/orcd/011/hglin/apptainer_cache
export TORCHDYNAMO_DISABLE=1 RC_PLATE_BOX=1 PYTHONUNBUFFERED=1
unset CC CXX
export PYTHONPATH="$PWD:$PWD/rl_games${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR=/tmp/${USER}_${SLURM_JOB_ID:-local}; mkdir -p "$TMPDIR"
echo "[success] node $(hostname -s) ckpt $CKPT -> $OUT"
apptainer exec --nv -B /orcd --env OMNI_KIT_ACCEPT_EULA=YES "$SIF" .venv_isaacsim/bin/python \
    experiments/dec03_fig1_render/record_rigid_successes.py --headless \
    --checkpoint "$CKPT" --experiment isaacsimenvs/tasks/cloth/config/runs/flaps_finetune.yaml \
    --num_envs ${NUM_ENVS:-48} --want ${WANT:-3} --max_steps ${MAX_STEPS:-3000} --label "$TAG" --out "$OUT" \
    "env.fold_pool.variant_groups=[box2split1_1000_locked,box2split2_1000_locked,box2split3_1000_locked]" \
    env.fold_pool.num_geometries=300 env.obs.pointcloud.compile_pointnet=false "$@" 2>&1 \
    | grep -E --line-buffered "^\[record\]|Traceback|Error:|error:|^\s+File|Exception"
ls "$OUT"/*.npz >/dev/null 2>&1 || { echo "[success] no successful episode recorded"; exit 1; }
experiments/newton_py experiments/nov27_controlled_evals/render_recording.py "$OUT" \
    --visual experiments/dec03_fig1_render/visual_wuji.npz 2>&1 | grep -v libstdc | tail -15
ls -la "$OUT"
