#!/bin/bash
# State of the study's runs, one line each: watch.sh <job> ... [--until <epoch>] waits (checks every 2 min) until a job ends,
# reports a problem, logs nothing for 20 min, or every job is past <epoch>; then prints the lines and says why it stopped.
cd "$(dirname "$0")/../.."
UNTIL=0; JOBS=(); while [ $# -gt 0 ]; do case $1 in --until) UNTIL=$2; shift 2 ;; *) JOBS+=("$1"); shift ;; esac; done
MAX_TRIES=${MAX_TRIES:-1}      # simulator starts that may fail before it counts as a problem (train.sh retries twice)
while :; do
    WHY=""; LINES=""; BEHIND=0
    for j in "${JOBS[@]}"; do
        log=slurm_logs/px_train_$j.out
        state=$(sacct -j "$j" -n -X --format=State%20 | tr -d ' ' | head -1)
        ep=$(grep -oP '^\[pc_rl\] epoch \K[0-9]+' "$log" 2>/dev/null | tail -1)
        t=$(grep -oP 'Time to train epoch\s+: \K[0-9.]+' "$log" 2>/dev/null | tail -20 | awk '{s+=$1} END {if (NR) printf "%.1f", s/NR}')
        retries=$(grep -c '^\[watch\] try' "$log" 2>/dev/null); insane=$(grep -cE 'INSANE|non-finite REWARD' "$log" 2>/dev/null)
        stage=$(grep -oE 'curriculum -> stage [0-9]+' "$log" 2>/dev/null | tail -1)
        LINES+="$j $(grep -oP 'name=0_pcrl_split_newplates_goal180_\K\S+' "$log" 2>/dev/null | head -1) $state epoch ${ep:-0} ${t:--} s/epoch retries ${retries:-0} bad-reward lines ${insane:-0} ${stage}"$'\n'
        case $state in RUNNING|PENDING|"") ;; *) WHY+="$j is $state; " ;; esac
        [ "${retries:-0}" -gt "$MAX_TRIES" ] && WHY+="$j failed to start $retries times; "
        grep -qE '^Traceback|CUDA out of memory|CUDA error' "$log" 2>/dev/null && WHY+="$j has an error in its log; "
        [ "$state" = RUNNING ] && [ -f "$log" ] && [ $(( $(date +%s) - $(stat -c %Y "$log") )) -gt 1200 ] && WHY+="$j logged nothing for 20 min; "
        [ "${ep:-0}" -lt "$UNTIL" ] && BEHIND=1
    done
    [ -n "$WHY" ] && break
    [ $BEHIND = 0 ] && { WHY="all past epoch $UNTIL"; break; }
    sleep 120
done
date -u; echo "$LINES"; echo "stopped: $WHY"
