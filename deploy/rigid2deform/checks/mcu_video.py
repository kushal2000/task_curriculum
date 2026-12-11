"""A clean 1080p video of a real TinyVP fold run: the real scene, what the Crazyflie's STM32 was given each step, and
what it answered.

    uv run --no-project --with matplotlib --with numpy --with imageio --with imageio-ffmpeg \
        python deploy/rigid2deform/checks/mcu_video.py <recording.jsonl> <tvp_log.npz> [--speed 0.5] [--title try6]

Inputs: the recording (recorder.py: <name>.jsonl with camera_frame lines, <name>.camera.mp4) and
the run's chip log (policy_tvp_real.py TVP_LOG with img / proprio / mem / action, as tvp_run writes). One video
frame per policy step k:
  - the real camera frame nearest the step's time
  - "chip input": the step's int8 frame, rebuilt exactly as tvp_fold_real.GrayQuantizer builds it (the 48 x 64
    depth image, and the 111 state bytes: joints, velocities, last command, palm / fingertips, memory)
  - "chip output": the chip's answer to that frame (used one step later): the arm's 7 and the hand's 20 actions,
    and the 8 memory values fed back next step
Writes <recording>.mcu.mp4 next to the recording.
"""

import argparse
import json
import sys
from pathlib import Path

import imageio.v3 as iio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tvp_fold_real import N_ACT, GrayQuantizer, load_bundle  # noqa: E402

BG, PANEL, TEXT, DIM = "#0e1116", "#171b22", "#e8eaed", "#8b93a1"
ACCENT, POS, NEG = "#4cc9f0", "#f8961e", "#4cc9f0"
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
STATE_GROUPS = [(0, 27, "joint angles"), (27, 54, "joint speeds"), (54, 81, "last command"),
                (81, 103, "palm & tips"), (103, 111, "mem")]


def panel(fig, rect, title=None):
    ax = fig.add_axes(rect)
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=DIM, labelsize=11, length=0)
    if title:
        ax.set_title(title, color=TEXT, fontsize=15, loc="left", pad=10, fontweight="bold")
    return ax


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("log")
    ap.add_argument("--speed", type=float, default=0.5, help="playback speed (1 = real time, 60 steps/s)")
    ap.add_argument("--title", default=None, help="run name in the header (default: from the file name)")
    a = ap.parse_args()
    rec = Path(a.recording)
    stem = str(rec.with_suffix(""))
    d = np.load(a.log)
    settings = json.loads(str(d["settings"]))
    meta, blob = load_bundle(HERE.parents[2] / settings["bundle"])
    quant = GrayQuantizer(meta["quant"])
    title = a.title or rec.stem.split("_", 2)[-1]

    cam_t, cam_i = [], []
    for line in open(rec):
        o = json.loads(line)
        if o["topic"] == "camera_frame":
            cam_t.append(o["msg"]["t"])
            cam_i.append(o["msg"]["frame"])
    cam_t, cam_i = np.asarray(cam_t), np.asarray(cam_i)
    video = iio.imread(stem + ".camera.mp4")
    T = len(d["t"])
    t_rel = d["t"] - d["t"][0]

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT})
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)

    # header
    fig.text(0.02, 0.955, "Folding with an int8 network on a Crazyflie microcontroller", fontsize=26, fontweight="bold")
    fig.text(0.02, 0.918, f"TinyVP fold policy  ·  {len(blob) // 1024} KB int8  ·  STM32F405 @ 168 MHz  ·  60 Hz  ·  "
             f"Flexiv Rizon 4s + Wuji Hand 2  ·  {title}", fontsize=14, color=DIM)
    speed_txt = fig.text(0.98, 0.955, f"{a.speed:g}× speed", fontsize=14, color=DIM, ha="right")
    del speed_txt

    # real scene
    ax_cam = fig.add_axes([0.02, 0.10, 0.555, 0.78])
    cam_im = ax_cam.imshow(video[0], aspect="equal")
    ax_cam.axis("off")
    clock = ax_cam.text(0.015, 0.975, "", transform=ax_cam.transAxes, fontsize=16, va="top", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.35", fc=BG, ec="none", alpha=0.75))
    ax_cam.text(0.985, 0.975, "real scene", transform=ax_cam.transAxes, fontsize=13, va="top", ha="right", color=DIM,
                bbox=dict(boxstyle="round,pad=0.35", fc=BG, ec="none", alpha=0.75))

    # chip input: the depth image
    x0 = 0.60
    fig.text(x0, 0.86, "CHIP INPUT", fontsize=13, color=ACCENT, fontweight="bold")
    ax_img = panel(fig, [x0, 0.60, 0.17, 0.24])
    cmap = LinearSegmentedColormap.from_list("depth", ["#1b2a49", "#3a6ea5", "#4cc9f0", "#caf0f8"])
    cmap.set_bad(PANEL)
    img_im = ax_img.imshow(np.ma.masked_equal(d["img"][0], 0), cmap=cmap, vmin=60, vmax=200, interpolation="nearest")
    ax_img.set_xticks([])
    ax_img.set_yticks([])
    ax_img.text(0.5, -0.1, "what the network sees: the sheet's depth, 48 × 64", transform=ax_img.transAxes,
                ha="center", fontsize=11, color=DIM)
    px_txt = ax_img.text(0.03, 0.95, "", transform=ax_img.transAxes, fontsize=11, va="top", color=DIM)

    # the chip
    ax_chip = fig.add_axes([0.80, 0.60, 0.18, 0.24])
    ax_chip.axis("off")
    ax_chip.add_patch(FancyBboxPatch((0.04, 0.06), 0.92, 0.88, boxstyle="round,pad=0.02,rounding_size=0.06",
                                     fc="#1f2630", ec=ACCENT, lw=2))
    ax_chip.text(0.5, 0.80, "Crazyflie STM32", ha="center", fontsize=15, fontweight="bold")
    ax_chip.text(0.5, 0.66, f"{meta['macs'] / 1e6:.2f} M multiply-adds", ha="center", fontsize=12, color=DIM)
    chip_ms = ax_chip.text(0.5, 0.42, "", ha="center", fontsize=26, fontweight="bold", color=ACCENT)
    ax_chip.text(0.5, 0.30, "compute on chip", ha="center", fontsize=11, color=DIM)
    trip_txt = ax_chip.text(0.5, 0.14, "", ha="center", fontsize=12, color=DIM)
    fig.add_artist(FancyArrowPatch((0.775, 0.72), (0.803, 0.72), transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=22, color=ACCENT, lw=2))

    # chip input: the 111 state bytes
    ax_st = panel(fig, [x0, 0.47, 0.38, 0.045])
    st_im = ax_st.imshow(np.zeros((1, 111)), cmap="RdBu_r", vmin=-128, vmax=127, aspect="auto",
                         interpolation="nearest")
    ax_st.set_yticks([])
    ax_st.set_xticks([(lo + hi - 1) / 2 for lo, hi, _ in STATE_GROUPS])
    ax_st.set_xticklabels([n for *_, n in STATE_GROUPS], fontsize=11, color=DIM)
    for lo, hi, _ in STATE_GROUPS[1:]:
        ax_st.axvline(lo - 0.5, color=BG, lw=3)
    fig.text(x0, 0.53, "+ the robot's state, 111 bytes", fontsize=12, color=DIM)

    # chip output
    fig.text(x0, 0.375, "CHIP OUTPUT", fontsize=13, color=POS, fontweight="bold")
    out_note = fig.text(x0 + 0.105, 0.375, "", fontsize=12, color=DIM)
    ax_arm = panel(fig, [x0, 0.13, 0.085, 0.22])
    arm_bars = ax_arm.bar(np.arange(7), np.zeros(7), color=POS, width=0.75)
    ax_arm.set_ylim(-1.05, 1.05)
    ax_arm.axhline(0, color=DIM, lw=0.8)
    ax_arm.set_xticks(np.arange(7))
    ax_arm.set_xticklabels([f"{i + 1}" for i in range(7)], fontsize=10, color=DIM)
    ax_arm.set_yticks([-1, 0, 1])
    ax_arm.set_xlabel("arm joints", color=DIM, fontsize=12)

    xs = np.concatenate([np.arange(4) + 5 * f for f in range(5)]).astype(float)
    ax_hand = panel(fig, [x0 + 0.10, 0.13, 0.205, 0.22])
    hand_bars = ax_hand.bar(xs, np.zeros(20), color=POS, width=0.75)
    ax_hand.set_ylim(-1.05, 1.05)
    ax_hand.set_xlim(-0.8, xs[-1] + 0.8)
    ax_hand.axhline(0, color=DIM, lw=0.8)
    ax_hand.set_xticks([1.5 + 5 * f for f in range(5)])
    ax_hand.set_xticklabels(FINGERS, fontsize=11, color=DIM)
    ax_hand.set_yticks([])
    ax_hand.set_xlabel("hand: 4 joints per finger", color=DIM, fontsize=12)

    ax_mem = panel(fig, [x0 + 0.32, 0.13, 0.06, 0.22])
    mem_im = ax_mem.imshow(np.zeros((8, 1)), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
    ax_mem.set_xticks([])
    ax_mem.set_yticks([])
    ax_mem.set_xlabel("memory\n→ next step", color=DIM, fontsize=11)

    frames = []
    for k in range(T):
        j = int(np.clip(np.searchsorted(cam_t, d["t"][k]), 0, len(cam_t) - 1))
        cam_im.set_data(video[min(int(cam_i[j]), len(video) - 1)])
        clock.set_text(f"t = {t_rel[k]:4.2f} s")

        img_q, prop_q = quant.quantize(d["img"][k], np.concatenate([d["proprio"][k], d["mem"][k]]))
        img_im.set_data(np.ma.masked_equal(d["img"][k], 0))
        px_txt.set_text(f"{int((d['img'][k] > 0).sum())} px")
        st_im.set_data(prop_q[None, :].astype(float))

        nxt = min(k + 1, T - 1)
        act, mem_out = d["action"][nxt], d["mem"][nxt]
        hold = bool(np.isnan(act).all())
        for b, v in zip(list(arm_bars) + list(hand_bars), np.nan_to_num(act)):
            b.set_height(v)
            b.set_color(DIM if hold else (POS if v >= 0 else NEG))
        mem_im.set_data(mem_out[:, None])
        out_note.set_text("holding the last command (no answer yet)" if hold else
                          "27 joint commands, −1 … 1, applied one step later")

        chip_ms.set_text(f"{d['chip_ms'][k]:.1f} ms" if np.isfinite(d["chip_ms"][k]) else "—")
        trip_txt.set_text(f"round trip over USB {d['trip_ms'][k]:.1f} ms" if np.isfinite(d["trip_ms"][k]) else "")

        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    fps = max(1, int(round(60 * a.speed)))
    frames += [frames[-1]] * int(fps * 1.5)                  # hold the last frame
    out_path = stem + ".mcu.mp4"
    iio.imwrite(out_path, np.stack(frames), fps=fps, codec="libx264", quality=8, macro_block_size=8)
    print(f"{out_path}: {T} steps, {fps} fps ({a.speed:g}x real time), 1920 x 1080")


if __name__ == "__main__":
    main()
