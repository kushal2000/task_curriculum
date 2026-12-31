"""Short text for the two pages, and the eight hand gestures in one picture (images/gestures_all.png)."""
import re
from pathlib import Path
from PIL import Image

W, H = 1200, 900
sheet = Image.new("RGB", (4 * W // 2, 2 * H // 2), "white")
for i in range(8):
    im = Image.open(f"images/gestures/gesture_{i+1}.png").convert("RGB").resize((W // 2, H // 2), Image.LANCZOS)
    sheet.paste(im, (i % 4 * W // 2, i // 4 * H // 2))
sheet.save("images/gestures_all.png"); sheet.save("page_24/gestures_all.png")

p = Path("page_24/index.html"); t = p.read_text()
def sub(pat, new, s, n=1):
    s, k = re.subn(pat, lambda m: new, s, count=n, flags=re.S); assert k, pat; return s
t = sub(r"<p>同一块 17 cm.*?</p>", "<p>暖色折过去，冷色不动。</p>", t)
for d, a in [("top to bottom", "25° → 41° → 65°"), ("bottom to top", "24° → 38° → 61°"),
             ("left to right", "20° → 42° → 62°"), ("right to left", "24° → 38° → 62°")]:
    t = sub(rf"<h2>{d}</h2><p>.*?</p>", f"<h2>{d}</h2><p>抬起 {a}</p>", t)
names = ["四指在下，拇指在上", "食指+中指+无名指在下，拇指在上", "中指+无名指+小指在下，拇指在上", "食指+中指在下，拇指在上",
         "中指+无名指在下，拇指在上", "拇指在下，食指+中指在上", "拇指在下，中指+无名指在上", "拇指在下，食指+中指+无名指在上"]
t = sub(r"<section><h2>top to bottom 抬起时的.*?</section>",
        '<section><h2>top to bottom 抬起：8 种手势</h2><img src="gestures_all.png" alt="8 种手势，两排四列">'
        '<ol style="columns:2 260px;margin:8px 0">' + "".join(f"<li>{n}</li>" for n in names) + "</ol></section>", t)
p.write_text(t)

p = Path("page/index.html"); t = p.read_text()
t = sub(r"<header>.*?</header>", "<header><h1>AgentReset 总体没有帮上忙</h1><p>只有 split 的 top2bottom 明显变好，strips 和 diag 都变差。</p></header>", t)
t = sub(r"<h2>数字.*?</h2>", "<h2>折叠成功率：AgentReset / 只从 home</h2>", t)
t = sub(r"<p>只从 home 的训练每个.*?</p>", "<p>从 home 开始，滑动不超过 4 cm 算成功。epoch 6000，各 1 个 seed。只从 home 的训练，home 起点多 4 倍。</p>".replace("多 4 倍", "是 4 倍"), t)
t = sub(r"<p>左边 AgentReset，右边.*?</p>", "<p>左 AgentReset，右只从 home。每行起点相同，例子是挑的。绿框是目标。</p>", t)
t = sub(r"<p>523 个.*?</p>", "<p>523 个相同起点：<b>80 %</b> / 5 %。只从 home 多半没掀起来。</p>", t)
t = sub(r"<p>511 个.*?</p>", "<p>511 个相同起点：21 % / <b>58 %</b>。AgentReset 多半折过去了，但板子滑远了。</p>", t)
t = sub(r"<p>510 个.*?</p>", "<p>510 个相同起点：53 % / <b>80 %</b>。</p>", t)
t = sub(r"<section><h2>AgentReset 怎么抽起点.*?</section>", """<section><h2>AgentReset 怎么做</h2>
<div class="scroll"><table><tr><th>起点</th><th>比例</th><th style="text-align:left">是什么</th></tr>
<tr><td>home</td><td>25 %</td><td style="text-align:left">平时的起点</td></tr>
<tr><td>平铺</td><td>25 %</td><td style="text-align:left">板子没动，手在去板边的路上</td></tr>
<tr><td>抬起</td><td>50 %</td><td style="text-align:left">手已经捏着抬起的一半</td></tr></table></div>
<div class="scroll"><img src="starts_strips_24.jpg" alt="strips 的起点：四个方向，每排 home、去板边路上两个、抬起三个角度"></div>
<h3>重抽</h3><p>成功率接近一半的起点多抽，总成功或总失败的少抽。实际力度很小，抬起的各类姿势仍接近均分。</p></section>""", t)
p.write_text(t)
