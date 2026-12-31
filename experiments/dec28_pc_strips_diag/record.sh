#!/bin/bash
# Videos of a policy from home (evaluate.sh's world, 128 envs): the episodes to results/videos/<name>/*.pkl, --count of them (one per
# direction and size in turn) to .mp4.   cluster/submit.sh --time=01:00:00 experiments/dec28_pc_strips_diag/record.sh <name>:<sheets>:<policy .pth> ...
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh" --task Isaacsimenvs-RigidCloth-Direct-v0
source experiments/dec28_pc_strips_diag/_runs.sh
for spec in "$@"; do
    IFS=: read -r name sheets ckpt <<<"$spec"
    OUT=$REPO/experiments/dec28_pc_strips_diag/results/videos/$name; rm -rf "$OUT"; mkdir -p "$OUT"
    [ -f "$ckpt" ] || { echo "[record] no $ckpt"; continue; }
    REC_OUT=$OUT REC_ENVS=128 REC_MODULE=isaacsimenvs.scripts.evaluation.eval run_watched "record_${name}_$JOB" "${PY[@]}" experiments/dec21_progress_goal/record_episodes.py "${HEADLESS[@]}" \
        --task Isaacsimenvs-RigidCloth-Direct-v0 --checkpoint "$ckpt" --policy_config pretrained_policy/config.yaml \
        --experiment experiments/dec28_pc_strips_diag/strips_diag_pc.yaml --num_envs 128 --sapg_expl_coef 0 --max_steps 700 \
        --success_tolerance 0.01 --num_assets_per_type 1 --single_variant --randomize --seed 3 --out "$OUT/eval.json" "${SHEET[$sheets]}" ${DESIGN[$sheets]}
    grep -h "^\[rec\]" "$LOG_DIR"/record_${name}_$JOB*.log 2>/dev/null >"$OUT/episodes.txt"
    # four folds, one per direction, and two failures
    .venv_isaacsim/bin/python - "$OUT" >"$OUT/pick.txt" <<'PY'
import glob, pickle, sys
folds, fails = {}, []
for p in sorted(glob.glob(sys.argv[1] + "/*.pkl")):
    r = pickle.load(open(p, "rb"))
    if "fold" in r["reason"]:
        folds.setdefault(round(r["dir0"] / 90) % 4, (p, r))
    elif len(fails) < 2:
        fails.append((p, r))
for k, (p, r) in sorted(folds.items()):
    print(p, f"fold_{90 * k}deg_{100 * r['side']:.0f}cm")
for i, (p, r) in enumerate(fails):
    print(p, f"fail{i}_{r['reason'][0] if r['reason'] else 'none'}_{100 * r['side']:.0f}cm")
PY
    while read -r pkl label; do
        MUJOCO_GL=egl .venv_isaaclab3/bin/python experiments/dec21_progress_goal/render_episode.py "$pkl" "$OUT/$label.mp4" </dev/null || echo "[record] $label failed"
    done <"$OUT/pick.txt"
    ls "$OUT"/*.mp4
done
