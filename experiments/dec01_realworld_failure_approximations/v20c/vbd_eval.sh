#!/bin/bash
cd /share/portal/kk837/task_curriculum_nov25
for P in default handkerchief; do SLURM_ARRAY_TASK_ID=0 CKPT=/share/portal/kk837/task_curriculum_nov25/outputs/material_finetune/2026-12-01_v20c_expressive_sheet/0_v20c_expressive_sheet/nn/snap_0_v20c_expressive_sheet_ep_500.pth CKPT_NAME=v20c_ep500 EVAL_TAG=v20 EVAL=eval_pinned_$P PROTOCOL=isaacsimenvs/tasks/cloth/config/eval/$P.yaml bash -c 'source experiments/nov27_controlled_evals/_vbd_eval.sh' > outputs/v20c/vbd_v20c_ep500_$P.log 2>&1 & done; wait; echo DONE > outputs/v20c/vbd_eval.done
