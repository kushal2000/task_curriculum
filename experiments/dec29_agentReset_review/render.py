"""Pictures of the starts and paired fold videos from probe_paired.py's results (left AgentReset, right home only, same sheet and start).
  MUJOCO_GL=egl .venv_isaaclab3/bin/python render.py starts <sheet>
  MUJOCO_GL=egl .venv_isaaclab3/bin/python render.py pairs <out.mp4> <sheet>:<env> ...     one row per env"""
import pickle, subprocess, sys, tempfile
from pathlib import Path
import imageio.v2 as imageio, numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = HERE / "results"
EPISODE = HERE / "render_episode_colour.py"
CLOSE = ROOT / "experiments/dec27_agentReset/results/side_push/videos/render_low.py"
FONT = ImageFont.truetype("/usr/share/fonts/opentype/unifont/unifont.otf", 32)
SHEET = dict(split="split", strips="strips", diag="center_precise_diag")
WHY = dict(timeout="超时", off_table="滑下桌子", airborne="板子离桌", finger_penetration="手指穿透", hand_far="手离太远")


def label(img, text):
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 44], fill=(255, 255, 255)); d.text((12, 4), text, fill=(20, 20, 20), font=FONT)
    return np.array(im)


def video(pkl):
    with tempfile.TemporaryDirectory() as t:
        subprocess.run([sys.executable, EPISODE, pkl, f"{t}/a.mp4", "--hold", "0"], check=True, stdout=subprocess.DEVNULL)
        return [f for f in imageio.get_reader(f"{t}/a.mp4")]


def outcome(e):
    if e["fold"]:
        return f"折好，滑动 {e['slide_cm']:.1f} cm"
    return f"失败，最终 {e['end_deg']:.0f} 度，滑动 {e['slide_cm']:.1f} cm"


def writer(path):
    return imageio.get_writer(path, fps=30, codec="libx264", quality=None, macro_block_size=8,
                              output_params=["-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])


if sys.argv[1] == "pairs":
    out, rows = Path(sys.argv[2]), []
    for item in sys.argv[3:]:
        sheet, env = item.split(":")
        row = []
        for name, title in (("agentReset", "AgentReset"), ("homeOnly", "只从 home")):
            pkl = RES / f"{sheet}_{name}_ep6000/episodes/home_{int(env):04d}.pkl"
            e = pickle.load(open(pkl, "rb"))
            row.append((video(pkl), f"{title}：{outcome(e)}"))
        rows.append(row)
    n = max(len(v) for r in rows for v, _ in r) + 30
    w = writer(out)
    for i in range(n):
        w.append_data(np.concatenate([np.concatenate([label(v[min(i, len(v) - 1)], t) for v, t in r], 1) for r in rows], 0))
    w.close()
    mid = [np.concatenate([label(v[int(len(v) * q)], t) for v, t in r for q in (.5, .99)], 1) for r in rows]
    imageio.imwrite(out.with_suffix(".png"), np.concatenate(mid, 0)[::2, ::2])
else:
    sheet, tiles = sys.argv[2], []
    folder = RES / f"{sheet}_agentReset_ep6000/episodes"
    picks = [("home", sorted(folder.glob("home_*.pkl"))[:1])] + [(k, sorted(folder.glob(f"start_{k}_*.pkl"))) for k in ("flat", "lifted")]
    for kind, files in picks:
        for f in files:
            e = pickle.load(open(f, "rb"))
            with tempfile.TemporaryDirectory() as t:
                if kind != "home":                      # one frame only; the renderer's stills start at the 7th
                    pickle.dump({**e, "frames": e["frames"] * 8}, open(f"{t}/e.pkl", "wb")); src = f"{t}/e.pkl"
                args = [EPISODE, f, "x.mp4"] if kind == "home" else [CLOSE, src, "x.mp4", "--side", "-1", "--dist", ".42", "--elev", "-22"]
                subprocess.run([sys.executable, *args, "--stills_only", "--still", f"{t}/s.png"], check=True, stdout=subprocess.DEVNULL)
                im = imageio.imread(f"{t}/s.png")[:, :720]
            imageio.imwrite(RES / f"starts_{sheet}_{kind}_{f.stem.split('_')[-1]}.png", im)
            tiles.append(label(im, f"{kind} {e['shape']} {100 * e['side']:.0f}cm"))
    while len(tiles) % 4:
        tiles.append(np.full_like(tiles[0], 255))
    imageio.imwrite(RES / f"starts_{sheet}.png", np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)], 0)[::2, ::2])
print("ok")
