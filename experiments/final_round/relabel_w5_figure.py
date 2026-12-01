"""Replace internal arm IDs in the mean-map figure with published arm names.

The underlying heatmaps are unchanged; only the eight text labels are redrawn.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FR = Path("reports/final_round")
src = FR / "w5_mean_maps_test.png"
out = FR / "w5_mean_maps_test_labeled.png"
im = Image.open(src).convert("RGB")
arr = np.asarray(im)

labels = [
    ("Orig Grad-CAM ln1 (mean)", "Orig rollout (mean)"),
    ("DullRazor Grad-CAM ln1 (mean)", "DullRazor rollout (mean)"),
    ("Orig-128 Grad-CAM ln1 (mean)", "Orig-128 rollout (mean)"),
    ("DM-AHR-rebuilt Grad-CAM ln1 (mean)", "DM-AHR-rebuilt rollout (mean)"),
]
font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 20)
draw = ImageDraw.Draw(im)

# Label bands sit above each heat-map row; find the dark glyph pixels there.
row_bands = [(5, 65), (292, 352), (580, 640), (868, 928)]
for row, (y0, y1) in enumerate(row_bands):
    for col, (x0, x1) in enumerate(((60, 450), (470, 890))):
        crop = arr[y0:y1, x0:x1]
        dark = (crop.max(axis=2) < 120) & ((crop.max(axis=2) - crop.min(axis=2)) < 35)
        ys, xs = np.where(dark)
        if len(xs) == 0:
            raise RuntimeError(f"no glyphs found at row {row} col {col}")
        bx0, bx1 = x0 + int(xs.min()) - 5, x0 + int(xs.max()) + 6
        by0, by1 = y0 + int(ys.min()) - 3, y0 + int(ys.max()) + 4
        draw.rectangle([bx0, by0, bx1, by1], fill=(255, 255, 255))
        text = labels[row][col]
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(((bx0 + bx1 - tw) / 2 - bbox[0], by0 + 1 - bbox[1]), text,
                  fill=(0, 0, 0), font=font)

im.save(out)
print(f"wrote {out} {im.size}")
