"""Make the four small example pictures of Figure 1 from Figure 3 (HRF image 09_g).

    pip install numpy pillow scikit-image
    python scripts/make_pipeline_tiles.py

The Frangi picture and the prompt points are computed again from the small image, for illustration only.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.filters import frangi
from skimage.morphology import skeletonize

FIG = Path(__file__).resolve().parent.parent / "paper" / "figures"
page = np.array(Image.open(FIG / "fig3_typical_hrf.png").convert("RGB")).astype(int)

# The six pictures are the large areas that contain dark pixels.
labels, _ = ndi.label(ndi.binary_opening(page.sum(2) < 740, np.ones((25, 25))))
boxes = [b for b in ndi.find_objects(labels) if min(b[0].stop - b[0].start, b[1].stop - b[1].start) > 800]
rows = sorted(boxes, key=lambda b: (b[0].start > page.shape[0] / 2, b[1].start))
assert len(rows) == 6, f"Expected 6 pictures, found {len(rows)}"
fundus, lora = page[rows[0]], page[rows[3]]
n = min(*fundus.shape[:2], *lora.shape[:2])
s = np.s_[int(.40 * n):int(.40 * n) + n // 3, int(.17 * n):int(.17 * n) + n // 3]          # one 256-pixel tile of 768

img = fundus[s].astype(np.uint8)
red, green, blue = np.moveaxis(lora[s], 2, 0)
pred = np.where(red > 128, 255, 0).astype(np.uint8)                                         # white and red pixels were predicted
v = frangi(img[..., 1] / 255., sigmas=(2, 3, 4, 5), black_ridges=True)
v = (255 * np.clip(v / np.percentile(v, 97), 0, 1)).astype(np.uint8)
for name, a in (("tile_image", img), ("tile_frangi", v), ("tile_vessels", pred)):
    Image.fromarray(a).resize((360, 360), Image.LANCZOS).save(FIG / f"{name}.png"); print("saved", name)

# Points: 16 on the centre lines of strong vessels (green circles) and 8 on the background (red crosses).
big = Image.fromarray(v).resize((720, 720), Image.LANCZOS).convert("RGB"); draw = ImageDraw.Draw(big)
small = np.array(Image.fromarray(v).resize((256, 256), Image.LANCZOS)); rng = np.random.default_rng(3)


def pick(mask, k, gap):
    """Random points that are not too close to each other, so that they stay readable."""
    chosen = []
    for y, x in rng.permutation(np.argwhere(mask)):
        if 12 < y < 244 and 12 < x < 244 and all((y - a) ** 2 + (x - b) ** 2 > gap ** 2 for a, b in chosen):
            chosen.append((y, x))
        if len(chosen) == k:
            break
    return chosen


for y, x in pick(skeletonize(ndi.binary_opening(small > 150, iterations=1)), 16, 34):
    y, x = y * 720 / 256, x * 720 / 256; draw.ellipse((x - 23, y - 23, x + 23, y + 23), fill="#19A974", outline="white", width=6)
for y, x in pick((ndi.distance_transform_edt(small < 150) > 11) & (small < 60), 8, 40):
    y, x = y * 720 / 256, x * 720 / 256
    for w, c in ((22, "white"), (12, "#E8453C")):
        draw.line((x - 18, y - 18, x + 18, y + 18), fill=c, width=w); draw.line((x - 18, y + 18, x + 18, y - 18), fill=c, width=w)
big.save(FIG / "tile_prompts.png"); print("saved tile_prompts")
