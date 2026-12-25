"""Task registry for isaacsimenvs.

Each task subpackage registers itself with gymnasium on import (side effect in its ``__init__.py``),
so importing ``isaacsimenvs`` is enough to expose every task id to ``gym.make`` / ``gym.spec``.
"""

from . import joint_reach  # Isaacsimenvs-JointReachFlexivWujiHumanLike-Direct-v0
from . import play         # Isaacsimenvs-Play{,FlexivWuji,FlexivWujiHumanLike,FlexivSharpa,SelfCollision}-Direct-v0

__all__ = ["joint_reach", "play"]
