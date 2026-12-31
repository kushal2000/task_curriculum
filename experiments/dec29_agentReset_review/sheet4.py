import imageio.v2 as i, numpy as np, sys
from PIL import Image, ImageDraw
src, out, *names = sys.argv[1:]          # one row per name: AgentReset left, home only right
rows = []
for n in names:
    k = []
    for r in ("ar", "home"):
        for t, x in enumerate(i.get_reader(f"{src}/{n.format(r=r)}.mp4")):
            if t in (40, 80, 130, 329): k.append(np.array(Image.fromarray(x).resize((248, 186))))
        nt = t + 1
        assert nt == 330 and x.shape == (480, 640, 3), (n, r, nt, x.shape)
    im = Image.fromarray(np.concatenate(k, 1)); ImageDraw.Draw(im).text((4, 4), n, fill="black"); rows.append(np.array(im))
i.imwrite(out, np.concatenate(rows, 0))
