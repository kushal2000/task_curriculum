"""One colour per strip of strips_d2: warm = the five that fold over (r5 at the far edge ... r1 at the crease), cool = the three that stay (l1 at the crease ... l3)."""
rgb = lambda h: [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [1]  # noqa: E731
STRIPS = dict(r5=rgb("b01020"), r4=rgb("ffd41c"), r3=rgb("7a4420"), r2=rgb("ff9cc8"), r1=rgb("f56a00"), l1=rgb("2458e0"), l2=rgb("35dcc6"), l3=rgb("6a2fb0"))
