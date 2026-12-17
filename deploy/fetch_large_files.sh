#!/bin/bash
# Fetch the files that are not in git (model weights, result data, hand-off bundles, FoundationPose's weights; list
# with sha256: deploy/large_files.sha256) from CSAIL into this checkout (and ~/ for "~/..." entries), and check each
# one's sha256. Files already present and correct are skipped. ONLY=<regex> fetches just the matching paths.
#
#   deploy/fetch_large_files.sh                  # /data/pulkitag mounted here: copy; otherwise rsync over ssh
#   deploy/fetch_large_files.sh me@slurm-login.csail.mit.edu      # rsync from that login (needs /data/pulkitag read)
set -eu
cd "$(dirname "$0")/.."
SRC=/data/pulkitag/users/khain/task_curriculum_large_files
HOST=${1:-}
sha() { sha256sum "$1" | cut -d' ' -f1; }
while read -r want size entry; do
  [[ -z "${want:-}" || "$want" == \#* ]] && continue
  [[ -n "${ONLY:-}" && ! "$entry" =~ $ONLY ]] && continue
  rel=${entry#\~/}                                   # its path under $SRC
  if [[ "$entry" == \~/* ]]; then path="$HOME/$rel"; else path="$entry"; fi
  if [ -f "$path" ] && [ "$(sha "$path")" = "$want" ]; then echo "ok       $path"; continue; fi
  mkdir -p "$(dirname "$path")"
  if [ -z "$HOST" ] && [ -r "$SRC/$rel" ]; then
    cp "$SRC/$rel" "$path"
  else
    rsync -a --partial "${HOST:-$USER@slurm-login.csail.mit.edu}:$SRC/$rel" "$path"
  fi
  if [ "$(sha "$path")" = "$want" ]; then echo "fetched  $path ($((size / 1000000)) MB)"; else echo "BAD sha256: $path" >&2; exit 1; fi
done < "$(dirname "$0")/large_files.sha256"
