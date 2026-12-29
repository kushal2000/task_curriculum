#!/bin/bash
# In a job: goes on with a scaled-hinge run (launch_scaled.sh) from its newest full checkpoint, until the in-place gate takes its first step
# (50 % folds over 50000 episodes), then stops. The gate stage is read from the run's shape_stats.jsonl (every 25 epochs); the run is
# ended once a full checkpoint (every 100 epochs) has been written after the step.
#   continue_until_gate.sh <120hz_it8 | 480hz_it8> <seed> <run dir> <max epoch>
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN=$1 SEED=$2 RUN_DIR=$3 MAX=$4
source experiments/dec23_physics_hz/runs.sh "$RUN"
LAST=$(ls -t "$RUN_DIR"/nn/last_*.pth "$RUN_DIR"/nn/periodic_*.pth | head -1)
if grep -q '"gate_stage": [1-9]' "$RUN_DIR/shape_stats.jsonl"; then echo "[until_gate] $RUN_DIR already past stage 0"; exit 0; fi
echo "[until_gate] $RUN seed $SEED from $LAST"
export RUN_TAG=${TAG}_untilgate WANDB=1 VIEWER=0
env "${SCALED_ENV[@]}" experiments/train.sh "${TRAIN[@]}" --checkpoint "$LAST" --checkpoint_load_mode resume --pc_actor_freeze_epochs 0 \
    agent.params.seed="$SEED" agent.params.config.max_epochs="$MAX" &
PID=$!
trap 'kill -TERM $PID 2>/dev/null; wait $PID; exit 143' TERM INT
MARK=$(mktemp)
STEPPED=""
while kill -0 $PID 2>/dev/null; do
    sleep 30 & wait $! || true
    DIR=$(ls -d outputs/2026-12-*/*/0_*_untilgate_s"$SEED"_"$SLURM_JOB_ID" 2>/dev/null | tail -1 || true)
    [ -n "$DIR" ] && [ -f "$DIR/shape_stats.jsonl" ] || continue
    if [ -z "$STEPPED" ] && grep -q '"gate_stage": [1-9]' "$DIR/shape_stats.jsonl"; then
        STEPPED=1; touch "$MARK"; echo "[until_gate] $(date -Is) the gate took its first step; waiting for the next checkpoint"
    fi
    if [ -n "$STEPPED" ] && [ -n "$(find "$DIR/nn" -name 'periodic_*.pth' -newer "$MARK" -mmin +0.5)" ]; then
        echo "[until_gate] $(date -Is) stopping"; kill -TERM $PID; wait $PID || true; exit 0
    fi
done
wait $PID
