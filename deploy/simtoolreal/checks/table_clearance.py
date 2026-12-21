"""How close the robot comes to the table in record_lift.py rollouts: points on the Rizon4s + Wuji URDF's
collision meshes (link3 on; base_link, link1 and link2 stand at the base mount) against the spec's table boxes,
the real lab table's slab (bare top z 0.291) and the black foam pad on it (top z 0.327), each from its top
all the way down. Distances are deploy/utils/home_plan.py's (the move home avoids the same table).

    .venv_deploy/bin/python deploy/simtoolreal/checks/table_clearance.py <dir with openloop.npz> [...] [--margin_m 0.003]

One JSON line per rollout, for the open-loop replay (replay_q: what robot.mode=openloop sends) and the policy
run (q): the robot's closest approach to the table (cm; < 0: inside it), its link and step. "clear": every
step of both at least --margin_m from it. A rollout recorded on another table (openloop_meta.json
table_top_env) is flagged: re-record it. record_lift.py --table_margin_m uses TableClearance on the policy
run to choose its candidates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))   # for deploy.*
SPEC_DIR = REPO / "deploy/simtoolreal/spec"


class TableClearance:
    """distance(q_traj (T, 27)) -> (d (T,), link (T,)): the robot's signed distance to the spec's table
    boxes each step (m, < 0 inside), and the closest link. Its hand from the joint names (l_* / r_*)."""

    def __init__(self, joint_names) -> None:
        from deploy.utils.home_plan import RobotPoints, scene_from
        from deploy.utils.spec import load_spec
        side = "left" if any(str(j).startswith("l_") for j in joint_names) else "right"
        self.spec = load_spec(SPEC_DIR / f"spec_flexiv_wuji_{side}_hl.json")
        assert list(joint_names) == list(self.spec["joint_names"]), "rollout joint order != spec"
        self.robot = RobotPoints(self.spec)
        self.scene = {**scene_from({}, self.spec), "floor_z": -np.inf}   # the table only
        self.table_top = float(self.spec["table_top_z_env"])

    def distance(self, q_traj: np.ndarray) -> tuple[np.ndarray, list[str]]:
        d, links = [], []
        for q in np.asarray(q_traj, float):                # one at a time: the hand pose changes each step
            c, link = self.robot.clearance(q[None], self.scene)
            d.append(float(c[0]))
            links.append(link[0])
        return np.array(d), links


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("dirs", nargs="+", type=Path)
    p.add_argument("--margin_m", type=float, default=0.003)
    args = p.parse_args()
    tc = None
    for d in args.dirs:
        r = np.load(d / "openloop.npz")
        recorded_top = json.loads((d / "openloop_meta.json").read_text()).get("table_top_env")
        tc = tc or TableClearance(r["joint_names"])
        row = {"dir": str(d), "clear": True}
        if recorded_top is None or abs(recorded_top - tc.table_top) > 1e-3:
            row["WARNING"] = (f"recorded on a {recorded_top} table, not the real foam pad ({tc.table_top:.3f}): "
                              "re-record it with record_lift.py")
        for key, qk in (("replay", "replay_q"), ("policy", "q")):
            dist, links = tc.distance(r[qk])
            i = int(np.argmin(dist))
            ok = bool(dist[i] >= args.margin_m)
            row["clear"] &= ok
            row[key] = {"clear": ok, "min_cm": round(100 * float(dist[i]), 2), "link": links[i],
                        "step": i, "steps_within_margin": int((dist < args.margin_m).sum())}
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
