"""The density video's tiles: render_mujoco.py unchanged, at half speed, with one number: how far the hand is past the contact
surface (PhysX's own separation, shell_pen), now and the peak so far. Contact surface: our shell's top / Kushal's plate's top.

    render_press.py <results/*_press> <phase> <out.mp4> <fovy> <envs...> -- <labels...>"""
import re
import sys
from pathlib import Path

run, phase, out, fovy = sys.argv[1:5]
rest = sys.argv[5:]
envs, labels = rest[: rest.index("--")], rest[rest.index("--") + 1:]
code = (Path(__file__).resolve().parents[1] / "dec23_hinge_bounce/render_mujoco.py").read_text()
start = code.index('            pd = Z["pad_dist"][tt, env]')
end = code.index("        cols.append(np.asarray(im))")
number = '''            depth = 1e3 * Z["shell_pen"][R["marks"]["close"] : tt + 1, env]
            now, peak = (float(depth[-1]), float(depth.max())) if len(depth) else (0.0, 0.0)
            d.text((10, a.h + 8), f"penetration {now:.2f} mm   peak {peak:.2f} mm", fill=(200, 30, 20) if now >= 0.1 else (20, 20, 20), font=font)
'''
code = code[:start] + number + code[end:]
code, n = re.subn(re.escape("for t in range(t0, t1, 2):"), "for t in range(t0, t1):", code)
assert n == 1
shell = ["--no_shell"] if "kushal" in run else []
sys.argv = ["render_mujoco.py", f"{run}/{phase}_rec.pkl", out, "--envs", *envs, "--labels", *labels, "--w", "480", "--h", "296", "--fovy", fovy, "--frames", "70", "200", *shell]
exec(compile(code, "render_mujoco.py", "exec"), {"__name__": "__main__", "__file__": "render_mujoco.py"})
