#!/bin/bash
#SBATCH --job-name=train_overnight_families_staged
#SBATCH --partition=portal
#SBATCH --exclude=portal-compute-01
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=600G
#SBATCH --time=7-00:00:00
#SBATCH --chdir=/share/portal/kk837/task_curriculum_nov25
#SBATCH --output=/share/portal/kk837/task_curriculum_nov25/outputs/overnight_families/slurm_%x_%j.out
# The overnight families run in STAGES of ~1 billion env steps (Isaac Sim fixes every env's design at startup, so the
# design curriculum is a restart): each stage is one torchrun on 4 GPUs (12 288 envs per rank: every (design, sheet) pair of
# overnight_families.yaml), resumed from the stage before with its optimizer state.
#   MODE=curriculum  after each stage, make_weights.py turns the stage's per-(design, sheet) success into the
#                    probabilities with which the next stage's envs draw their pair (pairs near 50% most)
#   MODE=uniform     every stage holds every pair once (the control); the statistics are still written
#   FINGERTIPS=1     fold progress and success count only while all five fingertip pads were within a distance of
#                    the sheet in the last second; the distance tightens by stage: 3, 2, 1.5, then 1 cm
#   TOLS="0.02 0.015 0.01"  success-tolerance curriculum [m]: start at the first, step to the next once a stage's own-design
#                    fold success (all families, episode-weighted) reaches TOL_ADVANCE (default 0.25); the level is kept
#                    in <run>/tol_level.txt. Unset: the recipe's tolerance throughout.
#   RESUME_FROM=<ckpt> RESUME_EPOCH=<its epoch>  the first stage resumes that checkpoint (optimizer state, epoch) instead
#                    of loading BASE; with STAGES=1 STAGE_EPOCHS=<many>: one long run, no restarts (a new NAME: its own
#                    run directory, its checkpoints continuing the epoch count)
#   NAME=0_<run> MODE=curriculum [FINGERTIPS=1] sbatch -J <run> experiments/dec02_overnight_families/train_staged.sbatch [overrides]
#   smoke of the restart path: NGPU=1 ENVS=768 STAGE_EPOCHS=4 STAGES=3 WANDB=0 VIEWER=0 (sbatch --gres=gpu:1; add
#   agent.params.config.minibatch_size=3072 agent.params.config.central_value_config.minibatch_size=3072)
set -uo pipefail
NAME="${NAME:-0_overnight_families_${SLURM_JOB_ID:-local}}"; JOB="${SLURM_JOB_ID:-local}"
MODE="${MODE:-curriculum}"; NGPU="${NGPU:-4}"; STAGES="${STAGES:-40}"
# Envs per rank: 12 288 (a multiple of the checkpoint's 6 SAPG blocks and of the recipe's minibatch: 12288 x 32 = 16 x
# 24576, which stays as it is). If stage 0 dies early with it (GPU memory), the next smaller count is tried.
ENVS_TRY=(${ENVS:-12288 9216 6144}); ENVS=${ENVS_TRY[0]}; TRY=0
RUN_DIR="outputs/overnight_families/${NAME#0_}"; H=experiments/dec02_overnight_families
mkdir -p "$RUN_DIR"
export WANDB_DIR="$PWD/$RUN_DIR" PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYGLET_HEADLESS=1
export PYTHONPATH="$PWD:$PWD/rl_games" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True RC_PLATE_BOX=1 OMP_NUM_THREADS=8
# portal-compute-02: NCCL's GPU-to-GPU path (P2P/CUMEM, between the GPUs on one PCIe switch) hangs on the first
# collective (2026-12-03 nccl test: default timed out, NCCL_P2P_DISABLE=1 passed every all_reduce / send); that hung
# runs C and F there. Host shared memory instead -- 268 MB all_reduce in 32 ms, plenty for this model.
case "$(hostname -s)" in portal-compute-02) export NCCL_P2P_DISABLE=1; ISOLATE_GPUS=${ISOLATE_GPUS:-1}; echo "[overnight] $(hostname -s): NCCL_P2P_DISABLE=1";; esac
# ISOLATE_GPUS=1: each rank sees only its own GPU (rank_gpu.sh) -- compute-02's PhysX "illegal memory access" at the first step.
if [ "${ISOLATE_GPUS:-0}" = 1 ]; then RUNNER=(--no-python "$PWD/experiments/dec02_overnight_families/rank_gpu.sh" "${PY_BIN:-/share/portal/kk837/task_curriculum/.venv/isaacsim/bin}/python" -m)
else RUNNER=(-m); fi
FREE_KB=$(df -Pk /tmp | awk 'NR==2{print $4}'); if [ "${FREE_KB:-0}" -gt 8000000 ]; then TROOT=/tmp; else TROOT=$PWD/.cache/jobtmp; fi
export TMPDIR="$TROOT/${USER}_${JOB}"; mkdir -p "$TMPDIR"
echo "[overnight] host=$(hostname -s) job=$JOB commit=$(git rev-parse --short HEAD) (working tree, uncommitted) run_dir=$RUN_DIR mode=$MODE fingertips=${FINGERTIPS:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
BASE="${BASE:-pretrained_policy/finetune_base/play_pc_real_rl_from_dagger_tol75_c_last_20261130_2228.pth}"
[ -f "$RUN_DIR/envs.txt" ] && ENVS=$(cat "$RUN_DIR/envs.txt")     # a requeued job keeps the count that worked
stage_epochs() {   # ~1e9 env steps per stage, in whole 50-epoch blocks (STAGE_EPOCHS overrides)
  [ -n "${STAGE_EPOCHS:-}" ] && { echo "$STAGE_EPOCHS"; return; }
  python3 -c "print(max(50, round(1e9 / ($NGPU * $ENVS * 32) / 50) * 50))"; }
DIST=(0.03 0.02 0.015 0.01)
TOLS=(${TOLS:-}); TOL_ADVANCE="${TOL_ADVANCE:-0.25}"
TL=0; [ -f "$RUN_DIR/tol_level.txt" ] && TL=$(cat "$RUN_DIR/tol_level.txt")
PY="${PY_BIN:-/share/portal/kk837/task_curriculum/.venv/isaacsim/bin}"
E0=${RESUME_EPOCH:-0}
S=0
while [ "$S" -lt "$STAGES" ]; do
  SE=$(stage_epochs); PERIODIC=$(( SE < 50 ? SE : 50 )); E1=$(( E0 + SE ))
  CKPT_END="$RUN_DIR/$NAME/nn/periodic_${NAME}_ep_${E1}.pth"
  if [ -f "$CKPT_END" ]; then echo "[overnight] stage $S already done ($CKPT_END)"; E0=$E1; S=$((S + 1)); continue; fi   # a requeued job
  export CLOTH_DESIGN_STATS_DIR="$PWD/$RUN_DIR/design_stats/stage_$S"
  EXTRA=()
  if [ "$S" = 0 ] && [ -n "${RESUME_FROM:-}" ]; then
    LOAD=(--checkpoint "$RESUME_FROM" --checkpoint_load_mode resume)
  elif [ "$S" = 0 ]; then
    LOAD=(--checkpoint "$BASE" --checkpoint_load_mode weights --pc_actor_freeze_epochs "${FREEZE:-50}")
  else
    PREV="$RUN_DIR/$NAME/nn/periodic_${NAME}_ep_${E0}.pth"
    [ -f "$PREV" ] || { echo "[overnight] no checkpoint $PREV -- stop"; break; }
    LOAD=(--checkpoint "$PREV" --checkpoint_load_mode resume)
    W="$RUN_DIR/weights_stage_$S.npy"
    if [ "$MODE" = curriculum ] && [ -f "$W" ]; then EXTRA+=("env.fold_pool.geometry_weights=$PWD/$W"); fi
  fi
  if [ "${FINGERTIPS:-0}" = 1 ]; then
    D=${DIST[$(( S < 3 ? S : 3 ))]}
    EXTRA+=(env.reward.all_fingertips_contact_window_s=1.0 "env.reward.fingertip_pad_contact_dist=$D")
  else
    EXTRA+=(env.reward.fingertip_pad_contact_dist=0.03)      # logging only: the same 3 cm definition in every run
  fi
  if [ "${#TOLS[@]}" -gt 0 ]; then EXTRA+=("env.termination.ordered_tolerance=${TOLS[$TL]}"); fi
  echo "[overnight] === stage $S: epochs $E0 -> $E1, $ENVS envs x $NGPU GPUs ($(date '+%F %H:%M')) mode=$MODE extra: ${EXTRA[*]}"
  T0=$(date +%s)
  "$PY/torchrun" --standalone --nnodes=1 --nproc_per_node="$NGPU" "${RUNNER[@]}" \
      isaacsimenvs.scripts.training.train --distributed \
      --task Isaacsimenvs-RigidCloth-Direct-v0 --agent rl_games_sapg_cfg_entry_point --headless \
      --experiment "${RECIPE:-$H/overnight_families.yaml}" "${LOAD[@]}" \
      $([ "${VIEWER:-1}" = 1 ] && echo --capture_viewer --capture_viewer_epochs "${VIEWER_EVERY:-100}") \
      $([ "${WANDB:-1}" = 1 ] && echo --wandb_activate --wandb_project "${WANDB_PROJECT:-overnight_families}" --wandb_name "${NAME}_stage$S") \
      env.scene.num_envs="$ENVS" agent.params.config.expl_coef_block_size=$((ENVS / 6)) \
      agent.params.config.max_epochs=$E1 agent.params.config.periodic_save_every=$PERIODIC agent.params.config.snapshot_every=$PERIODIC \
      agent.params.seed="${SEED:-1}" agent.params.config.name="$NAME" hydra.run.dir="$RUN_DIR" "${EXTRA[@]}" "$@"
  RC=$?; DT=$(( $(date +%s) - T0 ))
  echo "[overnight] stage $S ended rc=$RC after $((DT / 60)) min ($(date '+%F %H:%M'))"
  if [ ! -f "$CKPT_END" ]; then
    if [ "$S" = 0 ] && [ "$DT" -lt 3600 ] && [ "$((TRY + 1))" -lt "${#ENVS_TRY[@]}" ] && ! ls "$RUN_DIR/$NAME/nn/"periodic_* >/dev/null 2>&1; then
      TRY=$((TRY + 1)); ENVS=${ENVS_TRY[$TRY]}
      echo "[overnight] stage 0 died within the hour with no checkpoint: retrying with $ENVS envs per rank"; continue
    fi
    echo "[overnight] stage $S left no checkpoint $CKPT_END -- stop (rc=$RC)"; break
  fi
  echo "$ENVS" > "$RUN_DIR/envs.txt"
  PRIOR=(); [ "$S" -gt 0 ] && PRIOR=(--prior "$RUN_DIR/design_stats/stage_$((S - 1))")
  "$PWD/.venv/isaacsim/bin/python" $H/make_weights.py --stats "$RUN_DIR/design_stats/stage_$S" "${PRIOR[@]}" \
      --out "$RUN_DIR/weights_stage_$((S + 1)).npy" --summary "$RUN_DIR/curriculum_stage_$S.json" 2>&1 | grep -v Warning
  if [ "${#TOLS[@]}" -gt 0 ] && [ -f "$RUN_DIR/curriculum_stage_$S.json" ]; then
    OLD=${TOLS[$TL]}; SUCC=$(python3 -c "import json;r=json.load(open('$RUN_DIR/curriculum_stage_$S.json'))['families'];print(sum(x['success']*x['episodes'] for x in r)/max(1,sum(x['episodes'] for x in r)))")
    if python3 -c "import sys;sys.exit(0 if $SUCC >= $TOL_ADVANCE else 1)" && [ "$((TL + 1))" -lt "${#TOLS[@]}" ]; then TL=$((TL + 1)); fi
    echo "$TL" > "$RUN_DIR/tol_level.txt"
    echo "[overnight] stage $S own-design fold success $SUCC at tolerance $OLD; next stage tolerance ${TOLS[$TL]} (advance at >= $TOL_ADVANCE)"
  fi
  E0=$E1; S=$((S + 1))
done
rm -rf "$TMPDIR"; echo "[overnight] finished at stage loop end ($(date '+%F %H:%M'))"
