"""A stand-in for aiowuji's WujiController when no hand is connected (robot.hand=fake): its joints are
wherever they are told to be. It has only the parts robot.py uses, so robot.py treats both the same.
move() goes there at max_velocity, as the real hand's does (a straight line, without its jerk limit);
set_now() is at once, and ends a move under way, as on the real hand.
With absent=True (robot.hand=none) it stands for a hand that is not connected: it stays at home (for
the workspace checks) and deploy/basic_control.py refuses to move it.
"""

import asyncio

import numpy as np

MOVE_HZ = 100.0


class FakeHand:
    dry_run = False       # it "follows" its targets
    error = None          # it never fails

    def __init__(self, q: np.ndarray, absent: bool = False) -> None:
        self.absent = absent  # robot.hand=none: no hand connected; basic_control refuses hand moves
        self.state = {"qpos": np.array(q, dtype=float)}
        self._moves = 0       # bumped by every set_now / move: a newer one ends the move under way

    def set_now(self, attr: str, q: np.ndarray) -> None:   # attr: "q_desired"
        self._moves += 1
        self.state = {"qpos": np.array(q, dtype=float)}

    async def move(self, q: np.ndarray, max_velocity: float) -> None:
        self._moves += 1
        mine = self._moves
        start, goal = self.state["qpos"].copy(), np.array(q, dtype=float)
        duration = float(np.abs(goal - start).max()) / max_velocity      # every joint arrives together
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        while True:
            s = 1.0 if duration <= 0 else min(1.0, (loop.time() - t0) / duration)
            self.state = {"qpos": start + s * (goal - start)}
            if s >= 1.0:
                return
            await asyncio.sleep(1.0 / MOVE_HZ)
            if self._moves != mine:      # set_now or another move took over
                return

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass
