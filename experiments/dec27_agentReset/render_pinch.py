"""An episode recorded by probe_pinch.py to .mp4 (render_episode.py), with the pinch drawn on it: a frame around the picture
while the half is pinched (orange: thumb against one finger, green: against two or more) and a timeline of the whole episode
at the bottom (same colours, grey: no pinch; white mark: now).

    MUJOCO_GL=egl .venv_isaaclab3/bin/python experiments/dec27_agentReset/render_pinch.py <pkl> <out.mp4>
"""
import pickle
import subprocess
import sys
from pathlib import Path

import imageio
import numpy as np

pkl, out = sys.argv[1], sys.argv[2]
here = Path(__file__).resolve().parent
raw = out + ".raw.mp4"
subprocess.run([sys.executable, str(here.parent / "dec21_progress_goal" / "render_episode.py"), pkl, raw], check=True)
pinch = pickle.load(open(pkl, "rb"))["pinch"]
COLOUR = {0: (150, 150, 150), 1: (255, 150, 0), 2: (0, 200, 70)}
colours = np.array([COLOUR[min(p, 2)] for p in pinch], dtype=np.uint8)
frames = imageio.mimread(raw, memtest=False)
w = imageio.get_writer(out, fps=30, codec="libx264", quality=None, macro_block_size=8,
                       output_params=["-crf", "25", "-preset", "slow", "-movflags", "+faststart", "-pix_fmt", "yuv420p"])
for i, im in enumerate(frames):
    im = np.array(im[..., :3])
    k = min(i, len(pinch) - 1)                                     # the last frame is held at the end
    height, width = im.shape[:2]
    if pinch[k] >= 1:
        for edge in (im[:8], im[:, :8], im[:, -8:]):
            edge[:] = colours[k]
    im[-22:] = colours[np.arange(width) * len(pinch) // width]     # the timeline
    x = k * width // len(pinch)
    im[-30:, max(x - 2, 0): x + 3] = 255
    w.append_data(im)
w.close()
Path(raw).unlink()
print("ok", out, f"pinched frames {sum(p >= 1 for p in pinch)}/{len(pinch)}")
