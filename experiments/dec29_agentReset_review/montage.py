import sys
from PIL import Image, ImageDraw
src, out, w, *cols = sys.argv[1:]; w = int(w); h = w * 3 // 4                  # rows: views, columns: gestures 1-8
o = Image.new("RGB", (8 * w, len(cols) * h))
for r, v in enumerate(cols):
    for g in range(8):
        o.paste(Image.open(f"{src}/gesture_{g+1}_{v}.png").convert("RGB").resize((w, h)), (g * w, r * h))
    ImageDraw.Draw(o).text((5, r * h + 5), v, fill="black")
o.save(out)
