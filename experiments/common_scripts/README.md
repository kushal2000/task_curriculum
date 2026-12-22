# Common scripts

Slurm submit files for the portal cluster. Each runs from the repository root and takes its
settings from the environment; extra arguments go to the Python script (flags or Hydra overrides).
Headers list every option.

| File | Runs |
| --- | --- |
| `train.sub` | `isaacsimenvs/train.py` on 1 GPU (SAPG) |
| `train_multigpu.sub` | the same on several GPUs of one node (torchrun; `--gres=gpu:N`, default 2; ENVS per rank) |
| `rank_gpu.sh` | gives each torchrun rank only its own GPU (`ISOLATE_GPUS=1`; on by default on portal-compute-02) |
| `eval.sub` | `isaacsimenvs/eval/episodes.py` on a checkpoint: mean goals per episode |
| `_common.sh` | sourced by all three: per-job temp dirs, provenance, and a retry when PhysX hangs at startup |

```bash
sbatch experiments/common_scripts/train.sub                                     # right hand, keypoints
ROBOT=left OBS=pointcloud NAME=left_pc sbatch -J left_pc experiments/common_scripts/train.sub
NAME=right_kp sbatch --array=0-2 experiments/common_scripts/train.sub           # seeds 1-3
SMOKE=1 sbatch experiments/common_scripts/train.sub                             # 2 epochs, 384 envs
CKPT=train_dir/rl_training/<date>_<name>/<time>/0_play_sapg/nn/last.pth sbatch experiments/common_scripts/eval.sub
```

Training goes to `train_dir/rl_training/<date>_<name>/<time>/`, evaluations to
`train_dir/eval/episodes/`, and Slurm's own logs to `slurm_logs/` (one `<name>_<job>.try<k>.log` per attempt).
