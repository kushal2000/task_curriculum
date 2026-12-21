#!/bin/bash
# SimToolReal's Play recipe from scratch, on the Flexiv + left or right Wuji.
#
#   sbatch scripts/cluster/sbatch_play_scratch.sh flexiv_left_wuji [run_name] [hydra overrides...]
#   sbatch scripts/cluster/sbatch_play_scratch.sh flexiv_right_wuji [run_name] [hydra overrides...]
#
# Submit it from the repo root.
#
# WHAT IS CHANGED FROM THE RECIPE
#
# The random force/torque impulses on the object (domain_randomization.force_scale and
# torque_scale, 20 and 2 by default) are off unless WRENCH_DR=on. Everything
# else is PlaySAPG.yaml as shipped, at SimToolReal's env count: 24576 envs on one GPU
# (pretrained_policy/config.yaml numEnvs), i.e. 6 SAPG blocks of 4096 -- the 6 in the released checkpoint's (6, 29) sigma.
# Play.yaml's 8192 would give 2 blocks, a different exploration setup.
#
# The interactive viewer loads assets/flexiv_wuji/ from raw GitHub at this branch, so it must be
# pushed. The launcher warns if it is not.

#SBATCH --job-name=play_scratch
#SBATCH --partition=portal
#SBATCH --time=7-00:00:00
#SBATCH --gres=gpu:nvidia_rtx_6000_ada_generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.out

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p slurm_logs

ROBOT="${1:?usage: sbatch_play_scratch.sh flexiv_left_wuji|flexiv_right_wuji [run_name] [overrides...]}"
case "$ROBOT" in
    flexiv_left_wuji) TASK=Isaacsimenvs-PlayFlexivLeftWuji-Direct-v0 ;;
    flexiv_right_wuji) TASK=Isaacsimenvs-PlayFlexivRightWuji-Direct-v0 ;;
    *) echo "unknown robot $ROBOT" >&2; exit 2 ;;
esac
RUN_NAME="${2:-play_scratch_${ROBOT}}_${SLURM_JOB_ID:-local}"
OVERRIDES=("${@:3}")
SEED="${SEED:-42}"
ENVS="${ENVS:-24576}"
CAPTURE_INTERVAL="${CAPTURE_INTERVAL:-6000}"
# off: the force/torque impulses are zeroed (the recipe change above); on: Play.yaml's 20 / 2.
WRENCH_DR="${WRENCH_DR:-off}"
case "$WRENCH_DR" in
    off) WRENCH=(env.domain_randomization.force_scale=0.0 env.domain_randomization.torque_scale=0.0)
         WANDB_GROUP="${WANDB_GROUP:-scratch_no_wrench}" ;;
    on) WRENCH=(); WANDB_GROUP="${WANDB_GROUP:-scratch_wrench}" ;;
    *) echo "WRENCH_DR must be on or off, got $WRENCH_DR" >&2; exit 2 ;;
esac
BRANCH="$(git rev-parse --abbrev-ref HEAD)"

export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONUNBUFFERED=1

if ! git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
    echo "[train] WARNING: branch $BRANCH is not on origin -- viewer meshes will 404." >&2
fi

echo "[train] robot=$ROBOT task=$TASK run=$RUN_NAME seed=$SEED envs=$ENVS wrench_dr=$WRENCH_DR host=$(hostname) branch=$BRANCH"
echo "[train] commit=$(git rev-parse --short HEAD) dirty=$(test -n "$(git status --porcelain)" && echo YES || echo no)"
echo "[train] overrides=${OVERRIDES[*]:-none}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

.venv_isaacsim/bin/python -m isaacsimenvs.train \
    --task "$TASK" \
    --agent rl_games_sapg_cfg_entry_point \
    --headless \
    --capture_viewer \
    --capture_viewer_len 600 \
    --capture_viewer_interval "$CAPTURE_INTERVAL" \
    --capture_viewer_env_id 0 \
    --capture_viewer_github_raw_base "https://raw.githubusercontent.com/kushal2000/task_curriculum/${BRANCH}/" \
    --capture_viewer_url_check warn \
    --wandb_activate \
    --wandb_project play_pretraining \
    --wandb_group "$WANDB_GROUP" \
    --wandb_name "$RUN_NAME" \
    "${WRENCH[@]}" \
    "env.scene.num_envs=${ENVS}" \
    "agent.params.config.name=0_${RUN_NAME}" \
    "agent.params.seed=${SEED}" \
    "${OVERRIDES[@]}"

echo "[train] exit=$?"
