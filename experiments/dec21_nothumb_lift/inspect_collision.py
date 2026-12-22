"""List the robot USD's collision prims for the finger links: approximation and world-free bounds."""
import sys
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402
for f in sys.argv[1:]:
  print("==", f, flush=True)
  st = Usd.Stage.Open(f)
  cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "proxy", "render", "guide"])
  for p in st.Traverse():
      path = str(p.GetPath())
      if not any(k in path for k in ("index_finger_distal", "index_finger_middle", "index_finger_tip")):
          continue
      if p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.MeshCollisionAPI) or "ollision" in path:
          en = UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() if p.HasAPI(UsdPhysics.CollisionAPI) else None
          ap = UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() if p.HasAPI(UsdPhysics.MeshCollisionAPI) else None
          box = cache.ComputeLocalBound(p).ComputeAlignedRange()
          print(path, p.GetTypeName(), "enabled", en, "approx", ap, "inst", p.IsInstance(), p.IsInstanceProxy(),
                [str(a) for a in p.GetAppliedSchemas()], "bbox", box.GetMin(), box.GetMax(), flush=True)

app.close()
