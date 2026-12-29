#!/bin/bash
# side_push.py: press none|stat|inner x fingers, one after another on one GPU (the fixed-sheet runs: branch yiboc/2026-12-28_snapshot_before_cleanup)
cd "$(dirname "$0")/../.."
ST="--design strips_d2_a100 --hold_steps 240"
one(){ n=$1; shift; echo "=== $n"; experiments/dec27_agentReset/run_side_push.sh --out experiments/dec27_agentReset/results/side_push/$n "$@" || echo "FAILED $n"; }
one s5_split_none --side index middle --press none
one s5_split_inner --side index middle --press inner
one s5_strips_none $ST --side index middle --press none
one s5_strips_inner $ST --side index middle --press inner
