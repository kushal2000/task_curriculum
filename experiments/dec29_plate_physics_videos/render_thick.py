"""render_six.py with see-through plates.   render_thick.py <results/*_thick> <phase> <out.mp4>"""
import sys
from pathlib import Path

path = Path(__file__).with_name("render_six.py")
code = path.read_text()
start = "sys.argv = ["
code = code.replace(start, '''for old, new in (("col = [0.86, 0.20, 0.13, 1] if any(t in label for t in MOVING) else [0.96, 0.72, 0.16, 1]",
                  "col = [0.86, 0.20, 0.13, 0.35] if any(t in label for t in MOVING) else [0.96, 0.72, 0.16, 0.35]"),
                 ("near.distance, near.azimuth, near.elevation = a.dist, a.azimuth, -1.5", "near.distance, near.azimuth, near.elevation = a.dist, a.azimuth, 0.0"),   # level with the plate's top:
                 ("np.array([tip[0], tip[1], c[2] + 0.006])", "np.array([tip[0], tip[1], c[2] + 0.0025])")):                                                 # what is below it is inside the plate
    assert code.count(old) == 1
    code = code.replace(old, new)
''' + start, 1).replace('if "kushal" in run or "noshell" in run else []', "if True else []").replace('"--fovy", "3"', '"--fovy", "2"')
exec(compile(code, str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})
