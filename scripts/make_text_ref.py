"""Render a text / logo image to use as the FIXED low-pass component (inverse hybrid).

    python scripts/make_text_ref.py "NYCU" data/text_nycu.png
    python scripts/make_text_ref.py "影像生成" data/text_ivg.png --invert

From far away the class reads the text; up close it is whatever the high-pass prompt says.
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = ["/usr/share/fonts/noto-cjk/NotoSansCJK-Black.ttc", "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
         "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"]


def render(text: str, size=512, invert=False, lines_sep="|", fg=None, bg=None) -> Image.Image:
    font_path = next(p for p in FONTS if Path(p).exists())
    lines = text.split(lines_sep)
    dbg, dfg = ("black", "white") if invert else ("white", "black")
    bg, fg = bg or dbg, fg or dfg  # tip: pick mid-contrast colours that suit the high-pass prompt
    img = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(img)
    # largest font such that every line fits in 85 % of the width and all lines fit the height
    fs = size
    while fs > 8:
        f = ImageFont.truetype(font_path, fs)
        boxes = [d.textbbox((0, 0), ln, font=f) for ln in lines]
        if max(b[2] - b[0] for b in boxes) < 0.85 * size and sum(b[3] - b[1] for b in boxes) * 1.25 < 0.85 * size:
            break
        fs -= 4
    total = sum(b[3] - b[1] for b in boxes) * 1.25
    y = (size - total) / 2
    for ln, b in zip(lines, boxes):
        w, h = b[2] - b[0], b[3] - b[1]
        d.text(((size - w) / 2 - b[0], y - b[1]), ln, font=f, fill=fg)
        y += h * 1.25
    return img.filter(ImageFilter.GaussianBlur(1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("text", help="use | for line breaks")
    p.add_argument("out")
    p.add_argument("--invert", action="store_true", help="white text on black")
    p.add_argument("--fg", default=None, help="text colour, e.g. '#9DB85A'")
    p.add_argument("--bg", default=None, help="background colour, e.g. '#2E4A2B'")
    a = p.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    render(a.text, invert=a.invert, fg=a.fg, bg=a.bg).save(a.out)
    print("saved", a.out)
