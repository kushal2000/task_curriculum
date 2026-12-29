"""The training's hinge_from_geometry draw against hinge_formula.py: what PhysX holds after a reset.

    cluster/submit.sh --time=00:30:00 --job-name=hinge_dr_check experiments/dec23_hinge_bounce/run_check_dr.sh

Builds the env with mixed shapes and sizes, the decided ranges (S 0.5-1.5, zeta 1.5-3, 1-10 kg/m^2), reads every
hinge's stiffness, damping and armature back from PhysX and compares them with S x k1, zeta x 2 sqrt(k (I + J)) and
J = I from hinge_formula.py at the env's own side and mass draw; then redraws half the envs and steps 2 s.
"""
import argparse
import math
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
parser.add_argument("--experiment", default="")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--shapes", nargs="+", default=["box2_d0_a100", "split_d3_a100", "strips_d1_a100", "corner_flaps_d2_a075",
                                                     "center_precise_vert_d2_b3_a100"])
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import isaacsimenvs  # noqa: E402,F401  gym.register side effects
from isaacsimenvs.tasks.cloth.backends.rigid import assets as fsa  # noqa: E402
from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from hinge_formula import DESIGNS, hinge_thresholds  # noqa: E402


@hydra_task_config_with_yaml(args.task, "", experiment=args.experiment)
def main(env_cfg, _agent_cfg) -> None:
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = 0
    env_cfg.fold_pool.shapes = list(args.shapes)
    env_cfg.fold_pool.size_range = [0.10, 0.25]
    env_cfg.fold_pool.park_spacing = 0.5
    env_cfg.rigid_cloth.density = 1.0
    rd = env_cfg.domain_randomization.cloth
    rd.mass_scale = (1.0, 10.0)
    rd.hinge_from_geometry = True
    rd.hinge_stiffness_ratio = (0.5, 1.5)
    rd.hinge_damping_ratio = (1.5, 3.0)
    env = gym.make(args.task, cfg=env_cfg)
    inner = env.unwrapped
    b = inner.backend
    dr = b.physics_dr
    all_ids = torch.arange(args.num_envs, device=b.device)

    def check(tag: str) -> float:
        worst = 0.0
        for k, (sh, art) in enumerate(zip(b.shapes, b.arts)):
            keep, local = b.pool_rows(k, all_ids)
            envs = all_ids if keep is None else all_ids[keep]
            view = art.root_physx_view
            got = {n: getattr(view, f"get_dof_{n}")().to(b.device)[local.long()] for n in ("stiffnesses", "dampings", "armatures")}
            design = yaml.safe_load(next(DESIGNS.rglob(f"{sh.name}.yaml")).read_text())
            children = [n[len(fsa.JOINT_PREFIX):] for n in art.joint_names]
            for row, e in enumerate(envs.tolist()):
                th = hinge_thresholds(design, float(b.env_size[e]))
                rho = float(env_cfg.rigid_cloth.density) * float(dr.sample["mass"][e])
                S, zeta = float(dr.sample["hinge_stiffness_ratio"][e]), float(dr.sample["hinge_damping_ratio"][e])
                assert 0.5 <= S <= 1.5 and 1.5 <= zeta <= 3.0, (S, zeta)
                for j, c in enumerate(children):
                    stiff, inertia = S * rho * th[c]["k1"], rho * th[c]["I"]
                    want = dict(stiffnesses=stiff, armatures=inertia, dampings=zeta * 2.0 * math.sqrt(stiff * 2.0 * inertia))
                    for n, w in want.items():
                        worst = max(worst, abs(float(got[n][row, j]) / w - 1.0))
            mass = view.get_masses().to(b.device)[local.long()].sum(1)
            area = float(sh.aspect) * b.env_size[envs] ** 2
            worst_m = float((mass / (area * float(env_cfg.rigid_cloth.density) * dr.sample["mass"][envs]) - 1.0).abs().max())
            print(f"[check] {tag} {sh.name}: {len(envs)} envs, {len(children)} hinges, side {float(b.env_size[envs].min()):.3f}-"
                  f"{float(b.env_size[envs].max()):.3f} m, sheet mass error {worst_m:.1e}", flush=True)
        print(f"[check] {tag}: largest relative error of stiffness / damping / armature {worst:.2e}", flush=True)
        return worst

    env.reset()
    w1 = check("after the first reset")
    before = {k: dr.sample[k].clone() for k in ("hinge_stiffness_ratio", "hinge_damping_ratio", "mass")}
    half = all_ids[::2]
    dr.draw(half)
    assert all(bool((dr.sample[k][half] != before[k][half]).all()) for k in before), "the redraw changed nothing"
    assert all(bool((dr.sample[k][1::2] == before[k][1::2]).all()) for k in before), "the redraw touched other envs"
    w2 = check("after redrawing every second env")
    act = torch.zeros(args.num_envs, int(inner.cfg.action_space), device=b.device)
    finite = True
    for _ in range(120):
        obs = env.step(act)[0]
        finite &= all(bool(torch.isfinite(a.data.joint_pos).all()) for a in b.arts)
    print(f"[check] 120 control steps: hinge angles finite {finite}", flush=True)
    ok = w1 < 1e-3 and w2 < 1e-3 and finite
    print(f"[check] {'PASS' if ok else 'FAIL'}", flush=True)
    env.close()


main()
app.close()
