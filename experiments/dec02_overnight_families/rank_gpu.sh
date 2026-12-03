#!/bin/bash
# One GPU per torchrun rank (train_staged.sbatch, ISOLATE_GPUS=1; default on portal-compute-02): this rank sees ONLY
# its own GPU (CUDA_VISIBLE_DEVICES narrowed to entry LOCAL_RANK) and runs as LOCAL_RANK=0, so Kit, PhysX, Warp,
# torch and rl_games all use cuda:0 = that GPU and nothing can touch another GPU's memory. On compute-02 cross-GPU
# access is broken (NCCL P2P hangs, 2026-12-03 test) and ranks 1-3 died with PhysX "illegal memory access" at the
# first step. NCCL still connects the ranks (host shared memory; NCCL_P2P_DISABLE=1 there).
IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:?rank_gpu.sh needs CUDA_VISIBLE_DEVICES}"
GPU=${G[${LOCAL_RANK:?}]}
echo "[rank_gpu] rank ${RANK:-?} local ${LOCAL_RANK} -> GPU ${GPU} (of ${CUDA_VISIBLE_DEVICES})"
export CUDA_VISIBLE_DEVICES=$GPU LOCAL_RANK=0
exec "$@"
