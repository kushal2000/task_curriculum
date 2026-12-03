"""The render textures, from the photo scans in assets/fabric_textures and the oak in assets/textures:

    python figures/fig1_teaser/make_textures.py      # -> outputs/figures/fig1_teaser/tex/{denim,towel,cotton,napkin,oak}.png

Each scan is a 10 cm crop (the simulated sheet's size), so one texture repeat = one sheet. Denim keeps its own
colour; the other three keep only their weave (luminance, normalised) and are recoloured here. Cycles has no
texture tint in the spec, so to change a fabric's colour, edit TINTS and rerun.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "assets/fabric_textures"
OUT = ROOT / "outputs/figures/fig1_teaser/tex"
#: fabric -> (scan, sRGB tint, weave contrast); denim is used as photographed
TINTS = {"towel": ("terry_cloth", (236, 229, 214), 0.9),
         "cotton": ("stretch_poplin", (150, 172, 128), 0.7),
         "napkin": ("terlenka", (178, 62, 52), 0.8)}


def save(a, name):
    img = Image.fromarray(np.clip(a, 0, 255).astype("uint8"))
    img.resize((1024, 1024), Image.BICUBIC).save(OUT / f"{name}.png")


OUT.mkdir(parents=True, exist_ok=True)
save(np.asarray(Image.open(SRC / "denim_fabric_03.jpg").convert("RGB"), float), "denim")
for name, (scan, tint, amp) in TINTS.items():
    g = np.asarray(ImageOps.grayscale(Image.open(SRC / f"{scan}.jpg")), float)
    g = (g - g.mean()) / (g.std() + 1e-6)
    save(np.asarray(tint, float)[None, None, :] * (1 + 0.16 * amp * g[..., None]), name)
Image.open(ROOT / "assets/textures/oak.png").save(OUT / "oak.png")
print("textures ->", OUT)
