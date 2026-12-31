import json, sys
from pathlib import Path
import numpy as np
for cm in (10, 15, 25):
    d = Path(__file__).parent / f"results/{cm}cm"
    if not (d / "meta.json").exists(): print(cm, "not done"); continue
    m = json.loads((d / "meta.json").read_text())
    for ph in m["phases"]:
        z = np.load(d / f"{ph}.npz", allow_pickle=True); r = json.loads(str(z["marks"]))["release"]
        h = z["hinge"][r:, :, 0]; low = z["points"][r:, :, :, 2].min(axis=2) - m["sheet_mid"]
        for e, g in enumerate(m["grid"]):
            if ph in ("release_175", "release_60"):
                a = h[:, e]; opened = np.where(a < 10)[0]
                print(cm, ph, int(g["mass_scale"]), g["name"], "| k %.2g c %.2g J %.2g" % (g["stiffness"], g["damping"], g["armature"]), "| end %.0f min %.0f open@%s lift %.0f mm" % (a[-1], a.min(), f"{opened[0]/60:.2f}s" if len(opened) else "-", 1e3 * low[:, e].max()))
