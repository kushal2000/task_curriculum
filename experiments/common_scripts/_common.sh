# Sourced by the .sub files here: "source experiments/common_scripts/_common.sh". The job runs from the
# repository root (#SBATCH --chdir). Ported from task_curriculum_nov25/experiments/_common.sh (PhysX only).
#
# Sets:
#   PY      the Isaac Sim venv's python
#   TASK    the gym id of ROBOT (right | left, default right)
#   INDEX   this job's index in an array ($SLURM_ARRAY_TASK_ID, else 0)
#   JOB     a job id for names ($SLURM_ARRAY_JOB_ID / $SLURM_JOB_ID, else local<pid>)
# Functions: provenance, run_watched.

set -uo pipefail
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYGLET_HEADLESS=1
export PYTHONPATH="$PWD:$PWD/rl_games${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="$PWD/.venv_isaacsim/bin/python"

case "${ROBOT:-right}" in
    right) TASK=Isaacsimenvs-PlayFlexivRightWuji-Direct-v0 ;;
    left)  TASK=Isaacsimenvs-PlayFlexivLeftWuji-Direct-v0 ;;
    *)     echo "ROBOT must be right or left, got ${ROBOT}" >&2; exit 2 ;;
esac

INDEX="${SLURM_ARRAY_TASK_ID:-0}"
JOB="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local$$}}"
mkdir -p slurm_logs
# Per-job temp: Isaac Lab writes $TMPDIR/isaaclab (a shared /tmp/isaaclab may be another user's), and
# torch.compile / shader caches go there. On /tmp if it has room, else shared storage; removed at exit.
FREE_KB=$(df -Pk /tmp | awk 'NR==2{print $4}')
if [ "${FREE_KB:-0}" -gt 8000000 ]; then TROOT=/tmp; else TROOT="$PWD/.cache/jobtmp"; fi
export TMPDIR="$TROOT/${USER}_${JOB}_${INDEX}"
mkdir -p "$TMPDIR"
# Warp's kernel cache per job too: jobs compiling the same kernel into a shared ~/.cache/warp at the same
# time can read each other's half-written files (nov25, the point-cloud visibility kernels).
export WARP_CACHE_PATH="$TMPDIR/warp"
trap 'rm -rf "$TMPDIR"' EXIT

# One line of where and what: host, commit, uncommitted changes, GPUs.
provenance() {  # <log prefix>
    echo "[$1] host=$(hostname -s) job=$JOB index=$INDEX commit=$(git rev-parse --short HEAD)" \
         "dirty=$(test -n "$(git status --porcelain --untracked-files=no)" && echo YES || echo no)"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
}

# run_watched <log stem> <command...>: run the command in its own process group, tee its output to
# slurm_logs/<stem>.try<k>.log, and return its exit code.
#
# * PhysX's GPU pipeline sometimes dies at simulator start ("Fetching GPU Narrowphase failed! 700",
#   "PxgCudaMemoryAllocator") -- intermittently: the same config and machine also start fine -- and the
#   process then HANGS instead of exiting. The log is watched for those messages; the attempt is killed
#   and retried from scratch, up to PX_TRIES (default 3) attempts.
# * scancel kills the whole process group, so no re-parented python keeps the GPU.
run_watched() {
    local stem=$1; shift
    local fatal='Fetching GPU Narrowphase failed|Cuda context manager error|PxgCudaMemoryAllocator'
    local rc=1 try alog pid
    for try in $(seq 1 "${PX_TRIES:-3}"); do
        alog="slurm_logs/${stem}.try${try}.log"
        setsid "$@" > >(tee "$alog") 2>&1 &
        pid=$!
        trap 'kill -9 -- "-'"$pid"'" 2>/dev/null; rm -rf "$TMPDIR"; exit 143' TERM INT
        rc=""
        while kill -0 "$pid" 2>/dev/null; do
            if grep -qE "$fatal" "$alog" 2>/dev/null; then
                echo "[watch] try $try: PhysX GPU failure ($(grep -m1 -oE "$fatal" "$alog")); killing and retrying"
                kill -9 -- "-$pid" 2>/dev/null
                rc=86
                break
            fi
            sleep 15 & wait $!
        done
        if [ -z "$rc" ]; then wait "$pid"; rc=$?; else wait "$pid" 2>/dev/null; fi
        [ "$rc" -ne 86 ] && break
    done
    trap - TERM INT
    return "$rc"
}
