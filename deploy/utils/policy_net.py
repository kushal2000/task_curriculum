"""What every task's policy node shares: the trained network, its action -> joint targets, waiting for
the robot and the object before the first step, and the 60 Hz step clock. Needs torch.

    net = load_policy_net(cfg, num_actions)          # policy.checkpoint; its kind is read from the file
    net.warm_up()                                    # before the loop (the first call is slow)
    action = net.act(obs)                            # (27,) in [-1, 1], once per step, in order
    net.reset()                                      # a new episode: forget the past steps (LSTM)
    state, obj = wait_for_inputs(sub_state, sub_object)
    targets = action_to_targets(spec, prev_targets, action)
    t_next = time.perf_counter(); ... t_next = wait_step(t_next, dt, step)   # once per step, at its end

Two kinds of network, told apart by the checkpoint itself (checkpoint_kind):

| kind       | checkpoint                                 | obs for net.act                        | class           |
|------------|--------------------------------------------|----------------------------------------|-----------------|
| keypoints  | rl_games SAPG (+ policy.config, expl_coef) | (134,) observation.build_keypoints_obs | KeypointNet     |
| pointcloud | a distilled student: {model, env, ...}     | (proprio, points, mask), see           | pointcloud_net. |
|            | or an RL-tuned one: rl_games + <name>.json | rigid2deform/pc_obs.py                 | PointCloudNet   |

Both run on the CPU, one thread, one robot; both are LSTMs (net.reset() at an episode's start). Both
networks are the training code's own, loaded by path (training_module): player.py, distillation/student.py.

policy.stochastic: false = the mean action (mu, clamped to [-1, 1]); true = sampled as training's rollouts
sample it (rl_games continuous_a2c_logstd + clip_actions 1.0): a = clamp(mu + exp(logstd) * N(0, I), -1, 1),
a new draw every step, logstd the checkpoint's own (the SAPG block the net runs). Only a checkpoint with a
learned std: rl_games (keypoints, or an RL-tuned point-cloud one); a distilled student has none and is refused.
"""

import time
from pathlib import Path

import numpy as np
import torch

from .config import repo_path, training_module   # noqa: F401  (training_module: pointcloud_net's, this file's)
from .link import recv_latest
from .observation import NUM_OBS

OBJECT_LOST_BELOW_TABLE = 0.05   # m: object this far below the table top = fell off
KINDS = ("keypoints", "pointcloud")


def _read_checkpoint(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _kind(ckpt) -> str:
    if isinstance(ckpt, dict) and ("env" in ckpt or "pc_args" in ckpt):   # pc_args: saved before 11-19
        return "pointcloud"
    inner = ckpt.get(0, ckpt) if isinstance(ckpt, dict) else {}           # rl_games SAPG: {0: {...}}
    model = inner.get("model", {}) if isinstance(inner, dict) else {}
    return "pointcloud" if any(".pointnet." in k for k in model) else "keypoints"   # an RL-tuned cloud policy


def checkpoint_kind(checkpoint: Path) -> str:
    """'pointcloud' (a point-cloud policy: a distilled student, which carries env (pc_args before 11-19),
    or an rl_games one with a PointNet) or 'keypoints' (rl_games, no PointNet)."""
    return _kind(_read_checkpoint(checkpoint))


def load_policy_net(cfg, num_actions: int, kinds: tuple[str, ...] = KINDS):
    """The trained policy of cfg.policy.checkpoint, of the kind the file is (the table above).
    kinds: the ones the caller's loop can feed; another stops here."""
    # One CPU thread. The net is tiny (0.6 ms on 8 threads, 2 ms on 1, idle), but torch's default
    # thread pool spins on every core: with FoundationPose, the recorder and the viewer busy on the
    # same PC, it took 21 ms median, 50 ms p99, and the loop fell to 30 Hz. 1 thread under that load: 2.3 ms.
    torch.set_num_threads(1)
    path = repo_path(cfg.policy.checkpoint)
    stochastic = bool(cfg.policy.stochastic)
    ckpt = _read_checkpoint(path)
    kind = _kind(ckpt)
    if kind not in kinds:
        raise SystemExit(f"[policy_net] {path.name} is a {kind} policy; this loop runs {' | '.join(kinds)}")
    if kind == "pointcloud":
        from .pointcloud_net import PointCloudNet, from_rl, is_rl_checkpoint
        if is_rl_checkpoint(ckpt):                       # RL-tuned: converted, its env from <name>.json
            ckpt = from_rl(ckpt, path)
        return PointCloudNet(ckpt, num_actions, stochastic=stochastic)
    return KeypointNet(path, repo_path(cfg.policy.config), cfg.policy.expl_coef, num_actions, stochastic=stochastic)


class KeypointNet:
    """The keypoint policy: an LSTM (rl_games SAPG checkpoint) on the 134-number observation.

    Built through the training repo's isaacsimenvs/scripts/evaluation/player.py (rl_games reads
    pretrained_policy/config.yaml). SAPG trains several policy "blocks" that differ only in one extra
    input, the exploration coefficient; expl_coef 0.0 is the one trained on the task reward only.
    """

    kind = "keypoints"

    def __init__(self, checkpoint: Path, config: Path, expl_coef: float, num_actions: int,
                 stochastic: bool = False) -> None:
        player = training_module("isaacsimenvs/scripts/evaluation/player.py", "_play_player")
        self.player = player.PretrainedPlayer(config_path=config, checkpoint_path=checkpoint, num_envs=1,
                                              device="cpu", num_observations=NUM_OBS, num_actions=num_actions,
                                              expl_coef=expl_coef)
        self.stochastic = stochastic   # rl_games' own sampling: Normal(mu, exp(sigma of expl_coef's block)), clamped
        if stochastic:
            print("[policy_net] stochastic: a = clamp(mu + std * N(0, I), -1, 1), rl_games' sampling, "
                  f"the std of the expl_coef={expl_coef} block", flush=True)

    def reset(self) -> None:
        self.player.reset_rnn()

    def act(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            action = self.player.get_action(torch.from_numpy(np.asarray(obs, np.float32))[None],
                                          deterministic=not self.stochastic)
        return action[0].numpy().astype(np.float64)

    def warm_up(self) -> None:
        """One call (the first is slow), then forget it."""
        self.act(np.zeros(NUM_OBS, np.float32))
        self.reset()


def action_to_targets(spec: dict, prev_targets: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Policy action (27 numbers in [-1, 1]) -> joint position targets (rad), as the training env
    (action_utils.apply_action_pipeline, no delay):

    Arm (first 7): a velocity command, target = prev + dof_speed_scale * dt * action.
    Hand (last 20): an absolute position, -1 -> lower limit, +1 -> upper limit.
    Both then smoothed, new = 0.1 * target + 0.9 * prev, and clamped to the joint limits.
    """
    n = spec["num_arm_joints"]
    lo, hi = spec["joint_lower"], spec["joint_upper"]
    arm = np.clip(prev_targets[:n] + spec["dof_speed_scale"] * spec["policy_dt"] * action[:n], lo[:n], hi[:n])
    hand = lo[n:] + 0.5 * (action[n:] + 1.0) * (hi[n:] - lo[n:])
    a_arm, a_hand = spec["arm_moving_average"], spec["hand_moving_average"]
    arm = a_arm * arm + (1.0 - a_arm) * prev_targets[:n]
    hand = a_hand * hand + (1.0 - a_hand) * prev_targets[n:]
    return np.clip(np.concatenate([arm, hand]), lo, hi)


def wait_for_inputs(sub_state, sub_object, timeout_s: float = 30.0, recv_object=recv_latest,
                    what: str = "object_pose") -> tuple[dict, dict]:
    """Block until robot.py is ready (hand home, forwarding targets) and a perception message (`what`,
    read with recv_object: recv_latest, or link.recv_cloud for the binary point_cloud) has arrived.
    Starting earlier takes prev_targets from a hand still moving home: the first targets then jump."""
    state = obj = None
    t_end = time.time() + timeout_s
    while state is None or obj is None:
        if time.time() > t_end:
            missing = [name for name, m in (("ready joint_state", state), (what, obj)) if m is None]
            raise SystemExit(f"[policy] no {' and no '.join(missing)} after {timeout_s:.0f} s: is the publisher running?")
        new = recv_latest(sub_state)
        if new is not None and new.get("ready"):
            state = new
        obj = recv_object(sub_object) or obj
        time.sleep(0.01)
    return state, obj


def wait_step(t_next: float, dt: float, step: int, name: str = "policy") -> float:
    """Keep the loop at one step per dt: sleep until t_next + dt and return that as the next t_next.
    More than a whole step behind: say so and start again from now instead of catching up.
    Start with t_next = time.perf_counter() before the loop."""
    t_next += dt
    late = time.perf_counter() - t_next
    if late < 0:
        time.sleep(-late)
    elif late > dt:   # more than a whole step behind: don't try to catch up
        print(f"[{name}] step {step} {1000 * late:.0f} ms late", flush=True)
        t_next = time.perf_counter()
    return t_next
