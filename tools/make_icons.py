#!/usr/bin/env python3
"""Draws the app icon and the demo's icon. Needs Pillow. Usage: tools/make_icons.py"""
import os
from PIL import Image, ImageChops, ImageDraw, ImageFilter
ROOT = os.path.join(os.path.dirname(__file__), "..")

def lantern(n, flies):
    s = n / 1024
    im = Image.new("RGB", (n, n))
    d = ImageDraw.Draw(im)
    for y in range(n):
        k = y / n
        d.line([(0, y), (n, y)], fill=(int(14 + 22 * k), int(20 + 26 * k), int(58 + 50 * k)))
    light = Image.new("RGB", (n, n))
    ld = ImageDraw.Draw(light)
    r = 330 * s
    ld.ellipse([n / 2 - r, 560 * s - r, n / 2 + r, 560 * s + r], fill=(205, 130, 45))
    for x, y in flies:
        ld.ellipse([(x - 34) * s, (y - 34) * s, (x + 34) * s, (y + 34) * s], fill=(150, 210, 70))
    light = light.filter(ImageFilter.GaussianBlur(95 * s))
    im = ImageChops.add(im, light)
    d = ImageDraw.Draw(im)
    dark, warm, core = (52, 40, 48), (255, 208, 118), (255, 247, 220)
    box = lambda a, b, c, e: [a * s, b * s, c * s, e * s]
    d.arc(box(412, 170, 612, 400), 180, 360, fill=dark, width=int(30 * s))
    d.rounded_rectangle(box(362, 330, 662, 400), 26 * s, fill=dark)
    d.rounded_rectangle(box(392, 400, 632, 740), 40 * s, fill=warm)
    d.ellipse(box(452, 480, 572, 690), fill=core)
    for x in (392, 612):
        d.rectangle(box(x, 400, x + 20, 740), fill=dark)
    d.rounded_rectangle(box(342, 740, 682, 820), 26 * s, fill=dark)
    for x, y in flies:
        d.ellipse(box(x - 13, y - 13, x + 13, y + 13), fill=(240, 255, 180))
    return im

big = lantern(1024, [(190, 330), (830, 250), (815, 700), (205, 760), (300, 150)])
out = os.path.join(ROOT, "ios/Assets.xcassets/AppIcon.appiconset")
os.makedirs(out, exist_ok=True)
big.save(os.path.join(out, "icon.png"))
big.resize((256, 256), Image.LANCZOS).save(os.path.join(ROOT, "guest/demo/icon.jpg"), quality=92)
