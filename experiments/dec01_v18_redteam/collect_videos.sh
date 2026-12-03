#!/bin/bash
# Copy every red-team clip rendered under outputs/v18_redteam/ into experiments/dec01_v18_redteam/videos/<family>/...
# (git-ignored), keeping each render's folder name. Safe to rerun: only new or changed clips are copied.
#   experiments/dec01_v18_redteam/collect_videos.sh
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
DST=experiments/dec01_v18_redteam/videos
for f in $(find outputs/v18_redteam -name '*.mp4' 2>/dev/null); do
  rel=${f#outputs/v18_redteam/}                       # <family>/videos/<render>/<clip>.mp4  or  <render>/<clip>.mp4
  case "$rel" in */videos/*) rel="${rel%%/videos/*}/${rel#*/videos/}" ;; */*/*) ;; *) rel="misc/$rel" ;; esac
  mkdir -p "$DST/$(dirname "$rel")"
  cp -pu "$f" "$DST/$rel"
done
find "$DST" -name '*.mp4' | wc -l
