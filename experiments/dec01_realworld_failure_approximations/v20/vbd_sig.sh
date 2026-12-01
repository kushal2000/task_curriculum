#!/bin/bash
cd /share/portal/kk837/task_curriculum_nov25
export EVAL_SIGNATURE=1 EVAL_STABILITY=1 STAB_POP_MPS=5.0
run(){ SLURM_ARRAY_TASK_ID=0 CKPT=$1 CKPT_NAME=$2 EVAL_TAG=v20sig EVAL=eval_pinned_$3 PROTOCOL=isaacsimenvs/tasks/cloth/config/eval/$3.yaml bash -c 'source experiments/nov27_controlled_evals/_vbd_eval.sh' > outputs/v20/vbdsig_$2_$3.log 2>&1; echo "$2 $3 rc=$? $(date +%H:%M)" >> outputs/v20/vbd_sig.log; }
run /share/portal/kk837/task_curriculum_nov25/outputs/material_finetune/2026-11-29_v18_2flaps/0_v18_2flaps/nn/snap_0_v18_2flaps_ep_4200.pth v18b_ep4200 default & run /share/portal/kk837/task_curriculum_nov25/outputs/material_finetune/2026-12-01_v20a_curated_uniform/0_v20a_curated_uniform/nn/snap_0_v20a_curated_uniform_ep_1200.pth v20a_ep1200 default & wait
run /share/portal/kk837/task_curriculum_nov25/outputs/material_finetune/2026-11-29_v18_2flaps/0_v18_2flaps/nn/snap_0_v18_2flaps_ep_4200.pth v18b_ep4200 handkerchief & run /share/portal/kk837/task_curriculum_nov25/outputs/material_finetune/2026-12-01_v20a_curated_uniform/0_v20a_curated_uniform/nn/snap_0_v20a_curated_uniform_ep_1200.pth v20a_ep1200 handkerchief & wait
echo DONE >> outputs/v20/vbd_sig.log
