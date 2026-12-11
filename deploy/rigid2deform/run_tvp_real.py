"""run.py with policy_tvp_real.py (the TinyVP fold student on real inputs, the int8 network on the chip) in place of
policy.py: the robot, viewer and recorder nodes as run.py starts them. config.yaml's checks still run (mode and its
policy.checkpoint: the perception node needs a point-cloud mode; the student itself comes from TVP_BUNDLE)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from deploy.rigid2deform.policy import check  # noqa: E402
from deploy.utils.runner import run  # noqa: E402

if __name__ == "__main__":
    run(HERE / "config.yaml", HERE / "policy_tvp_real.py", check)
