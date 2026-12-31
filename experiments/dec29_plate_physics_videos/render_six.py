"""The density video's tiles: only the finger close-up, half speed, one tile per density, with the peak penetration drawn large.
Penetration: PhysX's own separation (shell_pen), how far the hand is past our shell's top / Kushal's plate's top; peak: from first contact to the end of the press.

    render_six.py <results/*_six> <phase> <out.mp4>"""
import re
import sys
from pathlib import Path

run, phase, out = sys.argv[1:4]
LABELS = ["0.06", "0.3", "1", "1.5", "3", "10"]
code = (Path(__file__).resolve().parents[1] / "dec23_hinge_bounce/render_mujoco.py").read_text()
a, b = code.index("        im = Image.fromarray(np.concatenate(ims, axis=0))"), code.index("        cols.append(np.asarray(im))")
tile = '''        im = Image.fromarray(ims[1])
        d = ImageDraw.Draw(im)
        tt = min(t, len(Z["pad_dist"]) - 1)
        m = R["marks"]
        depth = 1e3 * Z["shell_pen"][m["close"] : m["open"], env]
        now = float(1e3 * Z["shell_pen"][tt, env])
        big, mid = (ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", s) for s in (34, 22))
        d.rectangle([0, 0, a.w, 46], fill=(255, 255, 255))
        d.text((10, 10), f"{label} kg/m\\u00b2", fill=(20, 20, 20), font=mid)
        d.text((a.w - 10, 3), f"PEAK {depth.max():.2f} mm", fill=(205, 25, 20), font=big, anchor="ra")
        d.text((10, a.h - 32), f"now {now:.2f} mm", fill=(255, 255, 255), font=mid, stroke_width=2, stroke_fill=(20, 20, 20))
        d.rectangle([0, 0, a.w - 1, a.h - 1], outline=(255, 255, 255), width=2)
'''
code = code[:a] + tile + code[b:]
code, n = re.subn(re.escape("for t in range(t0, t1, 2):"), "for t in range(t0, t1):", code)
assert n == 1
sys.argv = ["render_mujoco.py", f"{run}/{phase}_rec.pkl", out, "--envs", *"012345", "--labels", *LABELS, "--w", "480", "--h", "296", "--fovy", "3", "--cols", "3", "--frames", "70", "200",
            *(["--no_shell"] if "kushal" in run or "noshell" in run else [])]
exec(compile(code, "render_mujoco.py", "exec"), {"__name__": "__main__", "__file__": "render_mujoco.py"})
