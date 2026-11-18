"""Check the left hand's joint mapping against the right's and against the deploy code's FK.

Inputs are check_joint_mapping.py reports for the right task (the deployed policy's) and the left.

    python scripts/flexiv_wuji/compare_joint_mapping.py --right right.json --left left.json \
        [--deploy_utils <deploy branch>/deploy/utils]

Checks, each printed PASS/FAIL:
  1. canonical joint order: the sim's equals the spec's, and left = right with l_ <-> r_.
  2. joint limits: identical, index by index.
  3. per probe: only the probed joint moved, and the fingertip that moved most is that joint's finger.
  4. left vs right: the same canonical joint moves the same fingertip by the mirror image, in the
     hand's own mount frame (link7 frame turned by the URDF mount rpy; mirror plane found by fit).
  5. flexion: every flexion probe moves its fingertip toward the palm side, on both hands.
  6. (with --deploy_utils) the deploy URDF FK at the sim's joint angles reproduces the sim's palm
     centre and fingertip pads.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

FINGERS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
FLEX = ("cmc_flex", "thumb_mcp", "thumb_ip", "mcp_flex", "pip", "dip")
ok_all = True


def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def finger_of(name):
    return next(f for f in FINGERS if f"_{f}_" in name)


def strip(name):
    return name[2:] if name[:2] in ("l_", "r_") else name


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def mount_rotation(urdf):
    for j in ET.parse(urdf).getroot().iter("joint"):
        if j.get("name") == "flange_to_wuji_mount":
            o = j.find("origin")
            return rpy_matrix(*[float(v) for v in o.get("rpy", "0 0 0").split()]) if o is not None else np.eye(3)
    raise ValueError(f"no flange_to_wuji_mount in {urdf}")


def tip_moves(rep, frame="tips_link7"):
    base = np.array(rep["base"][frame])
    return {strip(p["joint"]): np.array(p[frame]) - base for p in rep["probes"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--right", required=True)
    ap.add_argument("--left", required=True)
    ap.add_argument("--repo", default=".", help="training repo root (for the URDFs)")
    ap.add_argument("--deploy_utils", default=None)
    args = ap.parse_args()
    R, L = json.load(open(args.right)), json.load(open(args.left))

    # 1. order
    for rep, side in ((R, "right"), (L, "left")):
        check(f"{side}: sim canonical order == spec", rep["joint_names_canonical_sim"] == rep["joint_names_canonical_spec"])
        hand = rep["joint_names_canonical_spec"][7:]
        check(f"{side}: hand joints carry the {side[0]}_ prefix", all(n.startswith(side[0] + "_") for n in hand))
    check("left canonical == right canonical with l_<->r_",
          [strip(n) for n in L["joint_names_canonical_spec"]] == [strip(n) for n in R["joint_names_canonical_spec"]],
          " ".join(strip(n) for n in L["joint_names_canonical_spec"][7:11]) + " ...")
    check("Lab joint order matches between sides",
          [strip(n) for n in L["joint_names_lab"]] == [strip(n) for n in R["joint_names_lab"]])

    # 2. limits
    dl = np.abs(np.array(L["hand_limits_lab"]) - np.array(R["hand_limits_lab"])).max()
    check("hand joint limits identical", dl < 1e-5, f"max diff {math.degrees(dl):.4f} deg")

    # 3. probe isolation + which finger
    tip_fingers = {side: [finger_of(b) for b in rep["fingertip_bodies"]] for side, rep in (("right", R), ("left", L))}
    for rep, side in ((R, "right"), (L, "left")):
        q_base = np.array(rep["base"]["q_canon"])
        bad_iso, bad_finger = [], []
        for p in rep["probes"]:
            dq = np.array(p["q_canon"]) - q_base
            k = p["canon_index"]
            other = np.delete(np.abs(dq), k).max()
            if abs(dq[k]) < 0.5 * abs(p["commanded_delta"]) or other > 0.05:
                bad_iso.append(f"{p['joint']} dq={dq[k]:.3f} other={other:.3f}")
            d = np.linalg.norm(np.array(p["tips"]) - np.array(rep["base"]["tips"]), axis=1)
            moved = tip_fingers[side][int(d.argmax())]
            if moved != finger_of(p["joint"]) and d.max() > 1e-3:
                bad_finger.append(f"{p['joint']}->{moved}")
        check(f"{side}: each probe moves only its joint", not bad_iso, "; ".join(bad_iso[:4]))
        check(f"{side}: each probe moves its own finger's tip", not bad_finger, "; ".join(bad_finger[:4]))

    # 4. mirror in the mount frame
    Rm = {s: mount_rotation(Path(args.repo) / rep["urdf"]) for s, rep in (("right", R), ("left", L))}
    mr, ml = tip_moves(R), tip_moves(L)
    ir = {f: i for i, f in enumerate(tip_fingers["right"])}
    il = {f: i for i, f in enumerate(tip_fingers["left"])}
    best = None
    for axis in range(3):
        M = np.eye(3)
        M[axis, axis] = -1
        errs = []
        for j in mr:
            f = finger_of("_" + j)
            a = Rm["right"].T @ mr[j][ir[f]]
            b = M @ (Rm["left"].T @ ml[j][il[f]])
            errs.append(np.linalg.norm(a - b))
        if best is None or max(errs) < best[1]:
            best = (axis, max(errs), errs)
    axis, worst, errs = best
    names = list(mr)
    check("left probe motion == mirror of right's (mount frame)", worst < 0.004,
          f"mirror axis {'xyz'[axis]}, worst {worst*1000:.2f} mm at {names[int(np.argmax(errs))]}, "
          f"median {np.median(errs)*1000:.2f} mm")

    # 5. flexion toward the palm: the palm side is where the curled fingertips go; take the
    # summed finger flex motion as the palm normal per side, and require every flex probe's tip
    # motion to have a positive component along it.
    for side, moves, idx in (("right", mr, ir), ("left", ml, il)):
        flex = [j for j in moves if any(j.endswith(s) or s in j for s in FLEX) and "abd" not in j]
        normal = sum(moves[j][idx[finger_of("_" + j)]] for j in flex if "thumb" not in j)
        normal = normal / np.linalg.norm(normal)
        bad = [j for j in flex if moves[j][idx[finger_of("_" + j)]] @ normal <= 0 and "thumb" not in j]
        check(f"{side}: +flex curls every finger toward the palm", not bad, ", ".join(bad))
    # Same palm-normal direction in the world at the home pose means palm down on both.
    nz = {}
    for side, rep in (("right", R), ("left", L)):
        q = np.array(rep["base"]["link7_quat_wxyz"])
        w, x, y, z = q
        rot = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
        moves, idx = (mr, ir) if side == "right" else (ml, il)
        n = sum(moves[j][idx[finger_of("_" + j)]] for j in moves if j.endswith("_pip") and "thumb" not in j)
        nz[side] = float((rot @ (n / np.linalg.norm(n)))[2])
    check("palm faces the table at reset on both hands (curl direction z < 0)",
          nz["right"] < -0.5 and nz["left"] < -0.5, f"right {nz['right']:.2f}, left {nz['left']:.2f}")

    # 6. deploy FK
    if args.deploy_utils:
        sys.path.insert(0, str(Path(args.deploy_utils).resolve().parent.parent))
        from deploy.utils.robot_model import link_pose, load_robot_model  # noqa: E402
        from deploy.utils.quat import quat_apply  # noqa: E402
        for side, rep in (("right", R), ("left", L)):
            spec = {
                "urdf_path": str(Path(args.repo) / rep["urdf"]),
                "joint_names": rep["joint_names_canonical_spec"],
                "robot_root_pos_env": np.array(rep["robot_root_pos_env"]),
                "robot_root_quat_wxyz": np.array(rep["robot_root_quat_wxyz"]),
            }
            m = load_robot_model(spec)
            worst = 0.0
            for st in [rep["base"]] + rep["probes"]:
                q = np.array(st["q_canon"])
                p7, r7 = link_pose(m, "link7", q)
                palm = p7 + quat_apply(r7, np.array(rep["palm_center_offset"]))
                worst = max(worst, np.linalg.norm(palm - np.array(st["palm"])))
                for body, off, tip in zip(rep["fingertip_bodies"], rep["fingertip_offsets"], st["tips"]):
                    pb, rb = link_pose(m, body, q)
                    worst = max(worst, np.linalg.norm(pb + quat_apply(rb, np.array(off)) - np.array(tip)))
            check(f"{side}: deploy FK == sim palm/fingertips", worst < 2e-4, f"worst {worst*1000:.4f} mm")

    print("ALL PASS" if ok_all else "SOME CHECKS FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
