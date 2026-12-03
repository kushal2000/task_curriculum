#!/bin/bash
#SBATCH --partition=portal
#SBATCH --exclude=portal-compute-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=03:00:00
#SBATCH --chdir=/share/portal/kk837/task_curriculum_nov25
#SBATCH --output=/share/portal/kk837/task_curriculum_nov25/outputs/overnight_families/slurm_%x_%j.out
# Fold-hold check of ONE overnight family on all its (design, sheet) pairs: every pair starts in its designated half
# fold, hand away, and is watched for one 400-step episode at each bending length; own design, then its box2 emulation.
#   GROUP=ov1_cornerflaps NVAR=20 sbatch -J hold_check_<group> experiments/dec02_overnight_families/hold_check.sbatch
set -uo pipefail
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games RC_PLATE_BOX=1
export TMPDIR=/tmp/${USER}_hold_${GROUP}_${SLURM_JOB_ID}; mkdir -p $TMPDIR
A=outputs/overnight_families/fold_hold; mkdir -p $A
/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.tasks.cloth.tests.fold_hold_check --headless \
  --experiment experiments/dec02_overnight_families/overnight_families.yaml \
  --c ${CS:-0.005 0.008 0.012 0.016 0.02 0.026 0.032} --rounds_designs ${ROUNDS:-0 1} \
  --out "$A/${GROUP}_{design}_c{c}.csv" "env.fold_pool.variant_groups=[$GROUP]" env.fold_pool.num_geometries=$((200 * ${NVAR:-20})) \
  env.fold_pool.goal_task.hold_limit_table=null env.fold_pool.geometry_rank_offset=false "$@"
echo "rc=$? $(ls $A/${GROUP}_*_c*.csv 2>/dev/null | wc -l) csvs"
rm -rf $TMPDIR
