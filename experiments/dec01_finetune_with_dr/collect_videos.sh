#!/bin/bash
# Copy the per-bucket clips of render_buckets.sbatch (outputs/finetune_with_dr/<job name>/shard_XX/*.mp4, the shared
# look) into experiments/dec01_finetune_with_dr/box2_10cm_pinned_videos/<set>/<bucket>_<outcome>.mp4 (git-ignored).
#   experiments/dec01_finetune_with_dr/collect_videos.sh <render job name> <set, e.g. zeroshot_play/fold>
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
SRC=outputs/finetune_with_dr/$1; DST=experiments/dec01_finetune_with_dr/box2_10cm_pinned_videos/$2
mkdir -p "$DST"
for f in "$SRC"/shard_*/*.mp4; do
  [ -e "$f" ] || continue
  n=$(basename "$f"); n=${n#rigid_seed*_ep*_sgs_}          # fold-soft_w0.06-0.15_fast_off_table.mp4
  cp -p "$f" "$DST/$n"
done
ls "$DST" | wc -l
