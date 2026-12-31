#!/bin/bash
# Copy RL snapshots to the robot's policies, <name>.pth + <name>.json (the run's student_env.json), and check each as the robot loads it:
# deploy/rigid2deform/policy.py's own check, and the same cloud settings as the policies of stage8_newPlates.
#   to_deploy.sh <name>:<snapshot .pth> ...
set -euo pipefail
cd "$(dirname "$0")/../.."
LIVE=/home/yiboc/mit/task_curriculum_rigidPhysics      # its policy folder is the cleanup folder's too
OUT=deploy/rigid2deform/policy/pc/stage9_strips_diag_pinch; mkdir -p "$LIVE/$OUT"
for spec in "$@"; do
    name=${spec%%:*} ck=${spec#*:}; [ -f "$ck" ]
    cp "$ck" "$LIVE/$OUT/$name.pth"; cp "$(dirname "$ck")/../../student_env.json" "$LIVE/$OUT/$name.json"
    (cd "$LIVE" && .venv_deploy/bin/python - "$OUT/$name.pth" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
from deploy.rigid2deform import policy
from deploy.utils.config import load_config
ck = sys.argv[1]
policy.check(load_config(["mode=pc_goal", f"policy.checkpoint={ck}"], "deploy/rigid2deform/config.yaml"))
a, b = (json.loads(Path(p).read_text()) for p in (Path(ck).with_suffix(".json"),
        "deploy/rigid2deform/policy/pc/stage8_newPlates/pc_fromPlay_newPlates_split_alldirs.json"))
print(f"[to_deploy] {ck}: loads as pc_goal; cloud and layout as stage8: "
      f"{a['env']['obs'] == b['env']['obs'] and a['layout'] == b['layout']}")
PY
    )
done
