#!/bin/bash
#SBATCH --job-name=eval_pinned_handkerchief
#SBATCH --partition=portal
#SBATCH --exclude=portal-compute-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --array=0-1
#SBATCH --requeue
#SBATCH --chdir=/share/portal/kk837/task_curriculum_nov25
#SBATCH --output=/share/portal/kk837/task_curriculum_nov25/outputs/controlled_evals/slurm_%x_%A_%a.out
# VBD cloth, eval/handkerchief.yaml (a thin cotton handkerchief: sysid-calibrated bending, damping and frictions, 100 g/m^2), pinned
# start, sampled actions, both policies, 1 seed x 20 envs -> outputs/controlled_evals/eval_pinned_handkerchief/.
#   sbatch experiments/nov27_controlled_evals/eval_pinned_handkerchief.sbatch
EVAL=eval_pinned_handkerchief PROTOCOL=isaacsimenvs/tasks/cloth/config/eval/handkerchief.yaml \
  source experiments/nov27_controlled_evals/_vbd_eval.sh "$@"
