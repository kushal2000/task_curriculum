#!/bin/bash
# side_push_variants.py on strips_d2: how far in, and how close to the table, the side fingers push
cd "$(dirname "$0")/../.."
V="--variant p15:15:0:0 p30:30:0:0 p50:50:0:0 p75:75:0:0 low30:30:3:0 low50:50:3:0 low75:75:3:0 low50in:50:3:20"
one(){ n=$1; shift; echo "=== $n"; experiments/dec27_agentReset/run_side_push_variants.sh --design strips_d2_a100 --lift_steps 45 --hold_steps 120 --contact_height -3 1 --side index middle $V --out experiments/dec27_agentReset/results/side_push/$n "$@" || echo "FAILED $n"; }
# second round: keep pushing in on the way up
W="p50:50:0:0 p50in20:50:0:20 p50in40:50:0:40 p75in20:75:0:20 low50in20:50:3:20"
two(){ V="--variant $W --record 16 --film 160"; one "$@"; }
case $1 in
stat2) two v2_strips_stat --press stat --press_mm 15;;
none2) two v2_strips_none --press none;;
fixed) echo "the fixed sheet was removed, run it from the branch yiboc/2026-12-28_snapshot_before_cleanup" >&2; exit 2;;
stat) one v1_strips_stat --press stat --press_mm 15;;
none) one v1_strips_none --press none;;
esac
