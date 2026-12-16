"""run.py with policy_tvp.py (the TinyVP eraser student) in place of policy.py."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from deploy.utils.runner import run  # noqa: E402

if __name__ == "__main__":
    run(HERE / "config.yaml", HERE / "policy_tvp.py")
