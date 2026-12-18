"""Episodes that start with the sheet already pinched in the hand (``fold_pool.grasp_start_prob``).

The bank (``fold_pool.grasp_start_bank``, an ``.npz``) holds simulator states that were made and
checked offline (``experiments/dec15_plate2_hold/tools/make_bank.py``): the moving plate lifted to
some angle, the thumb on its inner face and the four fingers on its outer one, squeezed and held for
2 s. Per entry, in the env frame:

    size_mm          the sheet's side [mm]: an entry serves the envs of exactly that size
    joint_pos        (J,) the robot's joints as they settled, in ``joint_names`` order (Isaac Lab's)
    joint_target     (J,) the position targets that squeeze (the fingers' are past the plate's faces)
    sheet_root       (7,) the sheet articulation's root pose, wxyz
    hinge            the hinge angle [rad]
    table_z          the table root's height the state was made on
    contact_margin   the plates' rest offset the state was made with [m]

At a reset a share ``grasp_start_prob`` of the envs takes a uniformly drawn entry of its size: robot
joints, targets, sheet pose and hinge angle are written as stored, and the two physical quantities
the pinch depends on -- the table height and the plates' rest offset -- are set to the entry's
instead of drawn. Everything else (mass, hinge stiffness / damping / yield, the goal) is drawn as in
any other episode. An env whose size has no entry always starts as usual.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

__all__ = ["GraspStart"]

REPO_ROOT = Path(__file__).resolve().parents[5]


class GraspStart:
    def __init__(self, b) -> None:
        self.b = b
        p = b.cfg.fold_pool
        self.prob = float(p.grasp_start_prob)
        if len(b.arts) != 1:
            raise NotImplementedError("fold_pool.grasp_start_prob: the bank is of one shape; the pool has several")
        path = Path(p.grasp_start_bank)
        path = path if path.is_absolute() else REPO_ROOT / path
        bank = np.load(path, allow_pickle=False)
        names = [str(n) for n in bank["joint_names"]]
        if names != list(b.robot.joint_names):
            raise ValueError(f"{path}: joint order differs from the robot's")
        shape = str(bank["shape"])
        if shape != b.shapes[0].name:
            raise ValueError(f"{path}: made for {shape}, the pool runs {b.shapes[0].name}")
        dev = b.device
        order = np.argsort(bank["size_mm"], kind="stable")
        size_mm = bank["size_mm"][order].astype(np.int64)
        t = lambda k: torch.as_tensor(bank[k][order], device=dev, dtype=torch.float32)
        self.joint_pos, self.joint_target = t("joint_pos"), t("joint_target")
        self.sheet_root, self.hinge = t("sheet_root"), t("hinge")
        self.table_z, self.contact_margin = t("table_z"), t("contact_margin")
        env_mm = np.rint(b.env_size_np * 1000.0).astype(np.int64)
        first = np.searchsorted(size_mm, env_mm, side="left")
        count = np.searchsorted(size_mm, env_mm, side="right") - first
        self.first = torch.as_tensor(first, device=dev)
        self.count = torch.as_tensor(count, device=dev)
        #: (N,) whether the env's current episode started pinched, and from which entry.
        self.active = torch.zeros(b.num_envs, dtype=torch.bool, device=dev)
        self.entry = torch.zeros(b.num_envs, dtype=torch.long, device=dev)
        none = int((count == 0).sum())
        print(
            f"[fold_pool] pinched starts: p={self.prob:g}, {len(size_mm)} states from {path.name} "
            f"({int(count.min())}-{int(count.max())} per env; {none} envs of {b.num_envs} have none of their size)",
            flush=True,
        )

    def draw(self, env_ids: torch.Tensor) -> None:
        """Which of ``env_ids`` start pinched this episode, and from which entry; their rest offset is pinned."""
        n = int(env_ids.numel())
        dev = self.b.device
        count = self.count[env_ids]
        on = (torch.rand(n, device=dev) < self.prob) & (count > 0)
        pick = self.first[env_ids] + (torch.rand(n, device=dev) * count).long().clamp(max=(count - 1).clamp(min=0))
        self.active[env_ids] = on
        self.entry[env_ids] = torch.where(on, pick, torch.zeros_like(pick))
        dr = self.b.physics_dr
        if dr is not None:
            dr.pin_contact_margin[env_ids] = torch.where(on, self.contact_margin[self.entry[env_ids]], torch.nan)

    def robot_state(self, env_ids: torch.Tensor):
        """``(on (n,) bool, joint_pos (n, J), joint_target (n, J), table_z (n,))`` of ``env_ids``;
        the rows that are not ``on`` hold entry 0's values and are not to be used."""
        e = self.entry[env_ids]
        return self.active[env_ids], self.joint_pos[e], self.joint_target[e], self.table_z[e]

    def write_sheet(self, env_ids: torch.Tensor) -> None:
        """The stored sheet pose and hinge angle for the envs of ``env_ids`` that start pinched
        (after the pool placed every sheet of the reset flat)."""
        b = self.b
        ids = env_ids[self.active[env_ids]]
        if ids.numel() == 0:
            return
        e = self.entry[ids]
        pose = self.sheet_root[e].clone()
        pose[:, :3] += b.scene.env_origins[ids]
        art = b.arts[0]
        _keep, local = b.pool.local_rows(0, ids)
        art.write_root_pose_to_sim(pose, local)
        art.write_root_velocity_to_sim(torch.zeros((ids.numel(), 6), device=b.device), local)
        q = self.hinge[e].unsqueeze(1).expand(-1, art.num_joints).contiguous()
        art.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=local)
