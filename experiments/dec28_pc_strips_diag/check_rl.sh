#!/bin/bash
# At snapshot <epoch> of each RL run: evaluate.sh on it (one job per run), then the table and the training curves.
#   check_rl.sh <epoch> <sheets>:<seed>:<job> ...      ALL=1: also on all five designs of the family
#   ON=5090: the evaluations on gpu_5090 (when gpu_a100 has a queue)
cd "$(dirname "$0")/../.."
D=experiments/dec28_pc_strips_diag; source $D/_runs.sh
PART=(); [ "${ON:-}" = 5090 ] && PART=(--partition=gpu_5090 --gres=gpu:rtx5090:1 --mem=48G)
epoch=$1; shift; evals=() names=() jobs=()
for r in "$@"; do
    IFS=: read -r sheets seed job <<<"$r"; jobs+=("$job")
    until ck=$(compgen -G "outputs/*/*/*_$job/nn/snap_*_ep_$epoch.pth" | tail -1) && [ -n "$ck" ]; do
        squeue -h -j "$job" 2>/dev/null | grep -q . || { echo "$r ended before epoch $epoch"; ck=; break; }
        sleep 60
    done
    [ -n "$ck" ] || continue
    sleep 10; n=rl_${sheets}_${job}_ep$epoch; names+=("$n"); specs=("$n:$sheets:$ck")
    [ "${ALL:-0}" = 1 ] && names+=("${n}_alldesigns") && specs+=("${n}_alldesigns:${sheets}_all:$ck")
    evals+=("$(cluster/submit.sh --chdir="$PWD" --time=01:00:00 --job-name=eval_rl "${PART[@]}" "$EXCLUDE" $D/evaluate.sh "${specs[@]}")")
done
while [ ${#evals[@]} -gt 0 ] && squeue -h -j "$(IFS=,; echo "${evals[*]}")" 2>/dev/null | grep -q .; do sleep 20; done
.venv_isaacsim/bin/python $D/compare_table.py "${names[@]}"
.venv_isaacsim/bin/python $D/watch_rl.py --every 250 "${jobs[@]}"
