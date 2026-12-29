#!/bin/bash
# Which half turns over and which finger does it, for the point-cloud RL runs at one epoch: probe_rl.sh <epoch> <name>=<run dir> ...
# One GPU job each (about 2 min; started 20 s apart, run folders are named by the second). Then probe_table.py.
set -euo pipefail
cd "$(dirname "$0")/../.."
EPOCH=${1:?epoch}; shift; WAIT=0
for pair in "$@"; do
    CKPT=$(ls "${pair#*=}"/nn/snap_*_ep_"$EPOCH".pth)
    cluster/submit.sh --time=00:20:00 "--exclude=bos14-node-[030,032,033,035,036,040,042,047,051,057,058,059,062,068,086,092,094,099,100,104,105,109,110,112,116,120,121,123]" --job-name=probe_turning bash -c 'sleep "$0"; exec "$@"' $WAIT \
        env TAG=pcrl_${pair%%=*}_ep$EPOCH CKPT="$CKPT" experiments/dec21_progress_goal/probe_turning.sh
    WAIT=$((WAIT + 20))
done
