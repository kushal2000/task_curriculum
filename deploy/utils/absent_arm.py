"""robot.arm=none (deploy/basic_control.py): no arm connected, e.g. to work the hand alone. It stands
where it is assumed to be (home, for the workspace checks) and refuses to move; it has the parts of
aioflexiv's FlexivController that basic_control and deploy/nodes/robot.py's helpers use.
"""

import threading

import numpy as np

ABSENT = "robot.arm=none: the arm is not connected"


class AbsentArm:
    absent = True
    running = True        # read_q / hold work; the "pose" is the assumed one

    def __init__(self, q: np.ndarray, q_min, q_max) -> None:
        self.q_desired = np.array(q, dtype=float)
        self.state = {"qpos": self.q_desired.copy(), "qvel": np.zeros(len(q))}
        self.state_lock = threading.Lock()
        self.kp = self.kd = np.zeros(len(q))
        self.robot = type("Info", (), {"info": {"q_min": list(q_min), "q_max": list(q_max)}})()

    def set_now(self, attr: str, q) -> None:     # hold(): the target is where it is; nothing to do
        pass

    async def move(self, q, **_) -> None:
        if not np.allclose(q, self.q_desired):
            raise ValueError(ABSENT)

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass
