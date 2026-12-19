#!/bin/bash
# sbatch_play_scratch.sh's Play recipe on the MIT CSAIL cluster (slurm-login), one <=2-day chunk of a
# resumable chain. Same task, SAPG config, env count, seed and DR as sbatch_play_scratch.sh. What changes:
#   * partition / GPU / paths: CSAIL's vision-pulkitag-* partitions, which cap a job at 2 days.
#   * resume: every chunk of one run writes under runs/<RUN_BASE>/<job id>/. If an earlier chunk left
#     a checkpoint, this one restores the newest (--checkpoint_load_mode resume: weights, optimizer,
#     epoch/frame counters).
#   * no --capture_viewer: it loads meshes from GitHub at this branch, and this branch is not pushed.
#   * wandb only if logged in ($NETRC, default /data/scratch/$USER/.netrc); otherwise tensorboard only.
#
#   sbatch scripts/cluster/sbatch_play_csail.sh flexiv_wuji_human_like play_flexiv_left_dr [overrides...]
#   (normally through submit_play_flexiv_left_dr.sh, which chains several chunks)
#
#SBATCH --job-name=play_csail
#SBATCH --partition=vision-pulkitag-h100
#SBATCH --account=vision-pulkitag
#SBATCH --qos=vision-pulkitag-main
#SBATCH --time=2-00:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.out
set -uo pipefail
TC_ROOT="${TC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$TC_ROOT"
mkdir -p slurm_logs runs

ROBOT="${1:?usage: sbatch_play_csail.sh flexiv_wuji_human_like|flexiv_wuji_human_like_realtable|flexiv_wuji_right_human_like RUN_BASE [overrides...]}"
case "$ROBOT" in
    flexiv_wuji_human_like) TASK=Isaacsimenvs-PlayFlexivWujiHumanLike-Direct-v0 ;;
    flexiv_wuji_human_like_realtable) TASK=Isaacsimenvs-PlayFlexivWujiHumanLikeRealTable-Direct-v0 ;;
    flexiv_wuji_right_human_like) TASK=Isaacsimenvs-PlayFlexivWujiRightHumanLike-Direct-v0 ;;
    *) echo "unknown robot $ROBOT" >&2; exit 2 ;;
esac
RUN_BASE="${2:?run name}"
OVERRIDES=("${@:3}")
SEED="${SEED:-42}"
ENVS="${ENVS:-24576}"
WRENCH_DR="${WRENCH_DR:-on}"
case "$WRENCH_DR" in
    off) WRENCH=(env.domain_randomization.force_scale=0.0 env.domain_randomization.torque_scale=0.0) ;;
    on) WRENCH=() ;;
    *) echo "WRENCH_DR must be on or off, got $WRENCH_DR" >&2; exit 2 ;;
esac

RUN_DIR="runs/${RUN_BASE}/${SLURM_JOB_ID:-local}"
# Newest checkpoint from any earlier chunk of this run. SAPG writes the numbered nn/last_*_ep_*
# snapshots only at epochs save_frequency * k^2 (1k, 4k, 9k, ... 64k, 81k), and overwrites
# last/model.pth every 200 epochs, so last/model.pth is usually the newest. If a job died while
# writing it, rl_games' load_checkpoint falls back to last/model.pth.old (200 epochs older).
RESUME=()
LAST_CKPT="$(ls -t runs/"${RUN_BASE}"/*/*/nn/*.pth runs/"${RUN_BASE}"/*/*/last/model.pth 2>/dev/null | head -1 || true)"
if [ -n "$LAST_CKPT" ]; then
    RESUME=(--checkpoint "$LAST_CKPT" --checkpoint_load_mode resume)
fi

# Compute nodes cannot read the AFS home, so the wandb login lives in scratch:
#   NETRC=/data/scratch/$USER/.netrc .venv_isaacsim/bin/wandb login && chmod 600 /data/scratch/$USER/.netrc
export NETRC="${NETRC:-/data/scratch/$USER/.netrc}"
WANDB=()
if grep -qE "machine (api\.wandb\.ai|api\.forge\.coreweave\.com)" "$NETRC" 2>/dev/null || [ -n "${WANDB_API_KEY:-}" ]; then
    WANDB=(--wandb_activate --wandb_project play_pretraining --wandb_group "${WANDB_GROUP:-flexiv_left_dr}"
           --wandb_name "${RUN_BASE}_${SLURM_JOB_ID:-local}")
fi

export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONUNBUFFERED=1
# Shared nodes: /tmp/isaaclab can belong to another user (Isaac Lab logs to $TMPDIR/isaaclab/logs).
export TMPDIR="/tmp/${USER}_${SLURM_JOB_ID:-local}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
echo "[train] robot=$ROBOT task=$TASK run=$RUN_BASE dir=$RUN_DIR seed=$SEED envs=$ENVS wrench_dr=$WRENCH_DR host=$(hostname)"
echo "[train] commit=$(git rev-parse --short HEAD) dirty=$(test -n "$(git status --porcelain)" && echo YES || echo no)"
echo "[train] resume=${LAST_CKPT:-none} wandb=${WANDB[*]:-off} overrides=${OVERRIDES[*]:-none}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

.venv_isaacsim/bin/python -m isaacsimenvs.train \
    --task "$TASK" \
    --agent rl_games_sapg_cfg_entry_point \
    --headless \
    "${RESUME[@]}" \
    "${WANDB[@]}" \
    "${WRENCH[@]}" \
    "hydra.run.dir=${RUN_DIR}" \
    "env.scene.num_envs=${ENVS}" \
    "agent.params.config.name=0_${RUN_BASE}" \
    "agent.params.seed=${SEED}" \
    "${OVERRIDES[@]}"
echo "[train] exit=$?"
