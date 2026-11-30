#!/bin/bash
#SBATCH --partition=portal
#SBATCH --exclude=portal-compute-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --chdir=/share/portal/kk837/task_curriculum_nov25
#SBATCH --output=/share/portal/kk837/task_curriculum_nov25/outputs/cloth_model_unification/slurm_%x_%j.out
# Sheet-family throughput runs, one per line of RUNS ("family n num_envs"), into OUT (jsonl).
#   sbatch -J <name> --export=ALL,RUNS="hinge 2 1024;mesh 4 4096",OUT=outputs/cloth_model_unification/<x>.jsonl experiments/nov29_cloth_model_unification/sheet_speed.sbatch
set -uo pipefail
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/rl_games"
FREE_KB=$(df -Pk /tmp | awk 'NR==2{print $4}'); if [ "${FREE_KB:-0}" -gt 8000000 ]; then TROOT=/tmp; else TROOT=$PWD/.cache/jobtmp; fi
export TMPDIR=$TROOT/${USER}_${SLURM_JOB_ID}; mkdir -p "$TMPDIR"
nvidia-smi --query-gpu=name --format=csv,noheader
IFS=';' read -ra R <<< "$RUNS"
for r in "${R[@]}"; do set -- $r
  /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python experiments/nov29_cloth_model_unification/sheet_speed.py --headless \
    --family $1 --n $2 --num_envs $3 --out "$OUT" 2>&1 | grep -E "\[sheet_speed\]|Error|Traceback|error:" | head -20
done
rm -rf "$TMPDIR"
