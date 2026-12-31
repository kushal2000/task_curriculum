"""Numbers 1-8 on the gesture picture; the plain one stays as images/gestures_all.png."""
from PIL import Image, ImageDraw, ImageFont
im = Image.open("images/gestures_all.png"); d = ImageDraw.Draw(im)
f = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 44)
for i in range(8): d.text((i % 4 * 600 + 18, i // 4 * 450 + 10), str(i + 1), font=f, fill="#10223a")
im.save("images/gestures_all_numbered.png"); im.save("page_24/gestures_all.png")
