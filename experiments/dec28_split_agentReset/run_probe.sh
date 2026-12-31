#!/bin/bash
# probe_policy.py (dec27_agentReset) for this study's runs on one GPU: both kinds of run get the same starts (half from home), at the 12 cm and the 4 cm gate.
#   run_probe.sh <run name>:<job>:<epoch> ...       -> results/<run>_ep<epoch>_slide<gate>/ (episodes recorded at 12 cm)
#   SLIDES="0.12": only this gate
set -uo pipefail
cd "$(dirname "$0")/../.."
for r in "$@"; do
    IFS=: read -r name job epoch <<<"$r"
    ck=$(compgen -G "outputs/*/*/*_$job/nn/snap_*_ep_$epoch.pth" | tail -1)
    [ -n "$ck" ] || { echo "[probe] no checkpoint for $r" >&2; exit 2; }
    for slide in ${SLIDES:-0.12 0.04}; do
        out=experiments/dec28_split_agentReset/results/${name}_ep${epoch}_slide$slide
        record=8; [ $slide = 0.04 ] && record=0
        for try in 1 2 3; do
            experiments/dec27_agentReset/run_probe.sh --experiment experiments/dec28_split_agentReset/keypoint_split.yaml --checkpoint "$ck" --num_envs 4096 \
                --home_share 0.5 --record $record --out "$out" \
                "env.termination.gate_curriculum.max_in_place_dist=[$slide]" "env.termination.gate_curriculum.slide_penalty_scale=[0.0]"
            [ -s "$out/probe.json" ] && break
        done
    done
done
