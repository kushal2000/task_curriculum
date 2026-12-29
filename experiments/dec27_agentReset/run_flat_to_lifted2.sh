#!/bin/bash
# flat_to_lifted2.py on one GPU (see its docstring); the bank files default to the strips pinch states with the fingers under and the thumb on top
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
B=experiments/dec22_reset_bank/results_strips_d2
BANK="$B/index_middle_under_thumb_top_used/bank.pt $B/index_middle_ring_under_thumb_top_used/bank.pt $B/middle_ring_under_thumb_top_used/bank.pt $B/middle_ring_pinky_under_thumb_top_used/bank.pt $B/fingers_pinch_used/bank.pt"
for k in index_middle_under_thumb_top index_middle_ring_under_thumb_top middle_ring_under_thumb_top middle_ring_pinky_under_thumb_top fingers_pinch; do BANK="$BANK $B/${k}_used_relaxed/bank.pt"; done
exec .venv_isaacsim/bin/python experiments/dec27_agentReset/flat_to_lifted2.py --headless --bank $BANK "$@"
