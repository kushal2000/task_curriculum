#!/bin/bash
# One GPU per torchrun rank (train_multigpu.sub, ISOLATE_GPUS=1; the default on portal-compute-02): this
# rank sees ONLY its own GPU (CUDA_VISIBLE_DEVICES narrowed to entry LOCAL_RANK) and runs as LOCAL_RANK=0,
# so Kit, PhysX, Warp and torch all use cuda:0 = that GPU and nothing can touch another GPU's memory.
# From task_curriculum_nov25 (experiments/dec02_overnight_families/rank_gpu.sh).
IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:?rank_gpu.sh needs CUDA_VISIBLE_DEVICES}"
GPU=${G[${LOCAL_RANK:?}]}
echo "[rank_gpu] rank ${RANK:-?} local ${LOCAL_RANK} -> GPU ${GPU} (of ${CUDA_VISIBLE_DEVICES})"
export CUDA_VISIBLE_DEVICES=$GPU LOCAL_RANK=0
exec "$@"
