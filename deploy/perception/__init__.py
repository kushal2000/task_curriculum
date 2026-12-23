"""Pieces of the object pose pipeline (deploy/nodes/perception.py) that know the object's symmetry.

symmetry.py  the object's shape and appearance symmetry groups from its mesh and texture, and a colour vote between
             symmetric poses (which copy of the object the camera sees)
fusion.py    SymFuser: two cameras' poses of one object -> one pose, comparing them only up to the symmetries
flip.py      FlipCheck: per frame, switch the pose to another symmetric copy when the colour vote clearly prefers it
"""
