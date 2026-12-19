"""Draws session.json (a real run, recorded by record.py) as an animated GIF."""

import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

here = Path(__file__).parent
events = json.loads((here / sys.argv[3]).read_text())
out = Path(sys.argv[1])
TITLE = sys.argv[4]

S = 2
FONT = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 14 * S, index=0)
BOLD = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 14 * S, index=1)
CAP = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 13 * S, index=0)
CW = FONT.getlength("M")
LH = 21 * S
PAD = 20 * S
BAR = 30 * S
CAPH = 40 * S
ROWS = 15
W = int(PAD * 2 + CW * 82)
H = BAR + PAD + ROWS * LH + PAD // 2 + CAPH

BG, FG, DIM, BARC = (22, 24, 29), (220, 223, 228), (120, 126, 138), (40, 43, 50)
COLORS = {"0": FG, "2": DIM, "32": (110, 201, 128), "36": (98, 182, 222)}
RED, PROMPT, YELLOW = (240, 98, 98), (190, 150, 240), (232, 196, 106)

CAPTIONS = [
    (0.0, "The agent charges the card…", FG),
    ("killed", "…and the process is killed (kill -9) before it finishes.", RED),
    ("recover", "A new process finds the run in Postgres and takes it over.", YELLOW),
    ("done", "It finishes the turn. The card was charged once.", COLORS["32"]),
]


def spans(text):
    color, pos = FG, 0
    for m in re.finditer(r"\x1b\[(\d+)m", text):
        if m.start() > pos:
            yield text[pos : m.start()], color
        color = COLORS.get(m.group(1), FG)
        pos = m.end()
    if pos < len(text):
        yield text[pos:], color


def draw(lines, caption, cursor):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, BAR], fill=BARC)
    for i, c in enumerate([(237, 106, 94), (245, 191, 79), (98, 197, 84)]):
        x, y, r = PAD + i * 20 * S, BAR // 2, 6 * S
        d.ellipse([x - r, y - r, x + r, y + r], fill=c)
    title = TITLE
    d.text(((W - CAP.getlength(title)) / 2, BAR // 2), title, font=CAP, fill=DIM, anchor="lm")
    shown = lines[-ROWS:]
    for row, line in enumerate(shown):
        x, y = PAD, BAR + PAD + row * LH
        for text, color, font in line:
            d.text((x, y), text, font=font, fill=color)
            x += font.getlength(text)
        if cursor and row == len(shown) - 1:
            d.rectangle([x + 2, y + 2 * S, x + 2 + CW, y + LH - 4 * S], fill=FG)
    text, color = caption
    cy = H - CAPH
    d.rectangle([0, cy, W, H], fill=BARC)
    d.text((PAD, cy + CAPH // 2), text, font=CAP, fill=color, anchor="lm")
    return img


frames, durations = [], []


def frame(lines, caption, ms, cursor=False):
    frames.append(draw(lines, caption, cursor))
    durations.append(int(ms))


lines = []
caption = (CAPTIONS[0][1], CAPTIONS[0][2])
prompt = [("$ ", PROMPT, BOLD)]
frame([prompt], caption, 900, cursor=True)
recovering = False
for i, e in enumerate(events):
    nxt = events[i + 1]["t"] if i + 1 < len(events) else e["t"]
    wait = max(nxt - e["t"], 0) * 1000
    if e["kind"] == "cmd":
        if e["text"].endswith("--recover"):
            caption = (CAPTIONS[2][1], CAPTIONS[2][2])
            recovering = True
        if lines and lines[-1] == prompt:
            lines.pop()
        for k in range(1, len(e["text"]) + 1, 2):
            frame(lines + [prompt + [(e["text"][:k], FG, FONT)]], caption, 45, cursor=True)
        lines.append(prompt + [(e["text"], FG, FONT)])
        frame(lines, caption, 500)
    elif e["kind"] == "killed":
        caption = (CAPTIONS[1][1], CAPTIONS[1][2])
        lines.append([(e["text"], RED, BOLD)])
        lines.append(prompt)
        frame(lines, caption, 2600, cursor=True)
    else:
        lines.append([(t, c, FONT) for t, c in spans(e["text"])])
        last = i + 1 == len(events)
        if "card charged" in e["text"]:
            caption = (CAPTIONS[3][1], CAPTIONS[3][2])
        if last:
            frame(lines, caption, 5500)
        elif wait > 30:
            frame(lines, caption, max(wait, 350 if recovering else wait))

scale = int(sys.argv[2]) if len(sys.argv) > 2 else 1
sized = [
    f if scale == S else f.resize((W * scale // S, H * scale // S), Image.LANCZOS) for f in frames
]
keys = [
    sized[i]
    for i in sorted({0, len(sized) // 3, len(sized) // 2, (2 * len(sized)) // 3, len(sized) - 1})
]
sheet = Image.new("RGB", (sized[0].width, sized[0].height * len(keys)))
for n, k in enumerate(keys):
    sheet.paste(k, (0, n * k.height))
pal = sheet.quantize(colors=96, method=Image.Quantize.MEDIANCUT)
q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in sized]
q[0].save(
    out, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True, disposal=1
)
sized[-1].save(out.with_suffix(".png"))
print(
    out,
    len(frames),
    "frames",
    out.stat().st_size // 1024,
    "KB",
    f"{sized[0].width}x{sized[0].height}",
    sum(durations) / 1000,
    "s",
)
