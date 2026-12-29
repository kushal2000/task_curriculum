"""dec21's probe_drift.py with the RL exploration noise on the actions: each step's action (the policy's mean) gets
$NOISE_SCALE x the per-joint sigma of the last SAPG block of $NOISE_SIGMA_FROM (an rl_games checkpoint; the block that
trains without an entropy bonus, the one the training logs report), then the clamp to [-1, 1], as in the RL rollouts. Run by noise_probe.sh."""

import os
import runpy
import sys
from pathlib import Path

SCALE = float(os.environ["NOISE_SCALE"])


def patch(env_mod):
    import torch

    ckpt = torch.load(os.environ["NOISE_SIGMA_FROM"], map_location="cpu", weights_only=False)
    ckpt = ckpt[0] if 0 in ckpt else ckpt
    sigma = ckpt["model"]["a2c_network.sigma"][-1].float().exp()
    pre0 = env_mod.ClothEnv._pre_physics_step

    def pre_physics_step(self, actions):
        noise = SCALE * sigma.to(actions.device) * torch.randn_like(actions)
        return pre0(self, (actions + noise).clamp(-1.0, 1.0))

    env_mod.ClothEnv._pre_physics_step = pre_physics_step
    print(f"[noise_probe] action noise {SCALE:g} x sigma (mean {float(sigma.mean()):.2f})", flush=True)


class Hook:
    """Patch ClothEnv as soon as cloth_env is imported (probe_drift.py's own hook wraps this one)."""

    def find_spec(self, name, path, target=None):
        if name != "isaacsimenvs.tasks.cloth.cloth_env":
            return None
        sys.meta_path.remove(self)
        import importlib.util

        spec = importlib.util.find_spec(name)
        exec0 = spec.loader.exec_module

        def exec_module(module):
            exec0(module)
            patch(module)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, Hook())
runpy.run_path(str(Path(__file__).parents[1] / "dec21_angle_progress" / "probe_drift.py"), run_name="__main__")
