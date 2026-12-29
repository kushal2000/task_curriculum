#!/bin/bash
# One look at the strips / diag runs (jobs_strips_diag.txt, jobs_round*.txt): state, restarts, diverged-env messages, wandb, then status.py.
cd "$(dirname "$0")/../.."
LIST=$(mktemp); cat experiments/dec27_agentReset/jobs_strips_diag.txt experiments/dec27_agentReset/jobs_round[2-9].txt >"$LIST" 2>/dev/null
while read -r name _ _ _ job; do
    log=slurm_logs/px_train_$job.out
    printf '%s %-36s %-9s restarts %s, NaN lines %s, wandb %s, %s\n' "$job" "$name" "$(squeue -h -j "$job" -o %T 2>/dev/null || true)" "$(grep -c '\[watch\] try .* failure' "$log")" \
        "$(grep -ci 'non-finite REWARD\|INSANE' "$log")" "$(grep -oE 'runs/[A-Za-z0-9_]+' "$log" | tail -1)" "$(grep 'Time to train' "$log" | tail -1 | tr -s ' ')"
done <"$LIST"
.venv_isaacsim/bin/python experiments/dec27_agentReset/status.py "$LIST"
grep -hE "curriculum -> stage" $(awk '{print "slurm_logs/px_train_"$NF".out"}' "$LIST")
