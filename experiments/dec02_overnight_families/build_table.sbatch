#!/bin/bash
#SBATCH --partition=portal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --chdir=/share/portal/kk837/task_curriculum_nov25
#SBATCH --output=/share/portal/kk837/task_curriculum_nov25/outputs/overnight_families/slurm_%x_%j.out
# Builds the overnight hold-limit table once the 7 hold checks are done (submitted with --dependency=afterok:<checks>);
# fails (and so holds the training jobs that depend on it) if a family's CSVs are missing or the table is incomplete.
experiments/dec02_overnight_families/build_table.sh
