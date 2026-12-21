"""Task registry for isaacsimenvs.

Each task subpackage registers itself with gymnasium on import, so importing ``isaacsimenvs`` is
enough to expose every task id to ``gym.make`` / ``gym.spec``.
"""

from . import play  # Isaacsimenvs-PlayFlexiv{Left,Right}Wuji-Direct-v0

__all__ = ["play"]
