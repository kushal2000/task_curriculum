#!/bin/bash
#SBATCH --job-name=train_material_finetune_4gpu
#SBATCH --partition=portal
#SBATCH --exclude=portal-compute-01
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=7-00:00:00
#SBATCH --requeue
#SBATCH --chdir=/share/portal/kk837/task_curriculum_nov25
#SBATCH --output=/share/portal/kk837/task_curriculum_nov25/outputs/material_finetune/slurm_%x_%j.out
# The material finetune on 4 GPUs: torchrun, one rank per GPU, ENVS per rank (6144 x 4 = 24576 in all), each rank 6
# SAPG blocks of 1024. Recipe: isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml (+ dr/materials.yaml);
# starts from the clean point-cloud Play policy (BASE).
#   sbatch experiments/nov27_material_finetune/train_4gpu.sbatch [hydra overrides]
#   NAME=<run name> BASE=<checkpoint> ENVS=<per rank> sbatch ...
#   resume a run with the viewer: LOAD_MODE=resume BASE=<its periodic_*.pth> NAME=<new name> sbatch ...
set -uo pipefail
NAME="${NAME:-0_material_finetune_${SLURM_JOB_ID:-local}}"
JOB="${SLURM_JOB_ID:-local}"
RUN_DIR="outputs/material_finetune/$(date +%F)_${NAME#0_}"
mkdir -p "$RUN_DIR"
export WANDB_DIR="$PWD/$RUN_DIR" PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYGLET_HEADLESS=1
export PYTHONPATH="$PWD:$PWD/rl_games" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True RC_PLATE_BOX=1 OMP_NUM_THREADS=8
# Per-job temp (torch compile / shader caches, ~0.8 GB): on /tmp if it has room, else shared storage; removed at exit
FREE_KB=$(df -Pk /tmp | awk 'NR==2{print $4}'); if [ "${FREE_KB:-0}" -gt 8000000 ]; then TROOT=/tmp; else TROOT=$PWD/.cache/jobtmp; fi
export TMPDIR="$TROOT/${USER}_${JOB}"; mkdir -p "$TMPDIR"; echo "[material_finetune] TMPDIR=$TMPDIR (/tmp free ${FREE_KB} kB)"
echo "[material_finetune] host=$(hostname -s) job=$JOB commit=$(git rev-parse --short HEAD) run_dir=$RUN_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
BASE="${BASE:-pretrained_policy/finetune_base/play_pc_real_clean_ft5_last_20261127_1801.pth}"
ENVS="${ENVS:-6144}"
/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/torchrun --standalone --nnodes=1 --nproc_per_node=4 \
    -m isaacsimenvs.scripts.training.train --distributed \
    --task Isaacsimenvs-RigidCloth-Direct-v0 --agent rl_games_sapg_cfg_entry_point --headless \
    --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml \
    --checkpoint "$BASE" --checkpoint_load_mode "${LOAD_MODE:-weights}" \
    $([ "${VIEWER:-1}" = 1 ] && echo --capture_viewer --capture_viewer_epochs "${VIEWER_EVERY:-100}") --wandb_activate --wandb_project "${WANDB_PROJECT:-material_finetune}" --wandb_name "$NAME" \
    env.scene.num_envs="$ENVS" agent.params.config.expl_coef_block_size=$((ENVS / 6)) \
    agent.params.seed="${SEED:-1}" agent.params.config.name="$NAME" hydra.run.dir="$RUN_DIR" "$@"
RC=$?; rm -rf "$TMPDIR"; exit $RC
