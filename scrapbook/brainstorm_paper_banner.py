"""Red and gold, two flat styles: a printed paper page and a hanging cloth banner (no emblems).

Usage: python scrapbook/brainstorm_paper_banner.py OUT_DIR
"""

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # render.py is one folder up
import render as r  # pylint: disable=wrong-import-position

RNG = np.random.default_rng(7)
FLAT = math.sin(math.radians(45))
GOLD = np.array([0.80, 0.60, 0.22])
RED = np.array([0.62, 0.09, 0.10])

# Main roads on their own grid, same transform and crop as r.count
main = rasterize(
    (g for g in r.roads[r.roads["type"] == "Main Road"].geometry),
    out_shape=(r.H, r.W),
    transform=from_bounds(r.left, r.bottom, r.right, r.top, r.W, r.H),
    all_touched=True,
    dtype="uint8",
)[r.r0 : r.r1, r.c0 : r.c1] > 0
allr = r.count > 0
shade = r.shading(315, 30)
coast = r.mask ^ ndi.binary_erosion(r.mask, iterations=2)

# work at half resolution: about 2,500 px wide, enough for a 2,400 px output
def half(a):
    return a[::2, ::2]


def noise(shape, sigma, amp):
    return amp * ndi.gaussian_filter(RNG.normal(0, 1, shape), sigma) * sigma


def blend(base, colour, alpha):
    return base * (1 - alpha[..., None]) + np.asarray(colour) * alpha[..., None]


def crop_to(arr, mask, margin):
    rows, cols = np.nonzero(mask)
    m = int(margin * (cols.max() - cols.min()))
    return arr[max(rows.min() - m, 0) : rows.max() + m, max(cols.min() - m, 0) : cols.max() + m]


def save(img, name, width=2400):
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    im = im.resize((width, int(im.height * width / im.width)), Image.LANCZOS)
    im.save(r.OUT / name, quality=90)
    r.log(f"saved {name} {im.size}")


# ---------------------------------------------------------------- paper: a printed page
m, sh, mn, al, co = half(r.mask), half(shade), half(main), half(allr), half(coast)
hh, ww = m.shape
paper = np.ones((hh, ww, 3)) * np.array([0.95, 0.93, 0.88])
paper = paper * (1 + noise((hh, ww), 30, 0.02) + noise((hh, ww), 1, 0.012))[..., None]  # fibres and mottling
emboss = np.where(m, 1 + 0.55 * (sh - FLAT), 1.0)  # the relief pressed into the paper, no colour
page = paper * emboss[..., None]
page = blend(page, np.array([0.90, 0.85, 0.74]), 0.35 * m)  # land a shade warmer than the sea
page = blend(page, RED * 0.9, 0.8 * co)  # coast in red ink
foil = GOLD * (1 + noise((hh, ww), 3, 0.06))[..., None]  # gold foil catches light unevenly
page = page * (1 - 0.9 * (al & ~mn)[..., None]) + foil * 0.9 * (al & ~mn)[..., None]
page = blend(page, RED, 0.9 * mn)  # main roads in red
page = crop_to(page, m, 0.06)
# thin double gold rule around the page
H2, W2 = page.shape[:2]
for inset, t in [(int(0.022 * W2), 3), (int(0.030 * W2), 1)]:
    page[inset : inset + t, inset:-inset] = GOLD
    page[-inset - t : -inset, inset:-inset] = GOLD
    page[inset:-inset, inset : inset + t] = GOLD
    page[inset:-inset, -inset - t : -inset] = GOLD
save(page, "b7_paper.jpg")

# ---------------------------------------------------------------- banner: hanging red cloth
CLOTH = np.array([0.55, 0.07, 0.09])
flag = np.ones((hh, ww, 3)) * CLOTH
flag = flag * np.where(m, 1 + 0.35 * (sh - FLAT), 1.0)[..., None] * np.where(m, 1.08, 1.0)[..., None]
flag = blend(flag, GOLD, 0.95 * co)  # coast stitched in gold
flag = blend(flag, GOLD * 1.1, 0.9 * al)  # roads in gold thread
flag = crop_to(flag, m, 0.08)
fh, fw = flag.shape[:2]
fringe_h, pole_h, top_gap = int(0.10 * fh), int(0.035 * fh), int(0.05 * fh)
cloth = np.ones((fh + fringe_h, fw, 3)) * 0
cloth[:fh] = flag
# fringe: gold threads of slightly different lengths and brightness
x = np.arange(fw)
thread = 0.75 + 0.25 * np.sin(x * 2.1) * np.cos(x * 0.37) + RNG.normal(0, 0.08, fw)
length = (fringe_h * (0.8 + 0.2 * RNG.random(fw))).astype(int)
for j in range(fringe_h):
    on = j < length
    cloth[fh + j, on] = GOLD * thread[on, None] * (1 - 0.4 * j / fringe_h)
# weave texture and vertical folds (shading and a small sideways wave)
yy, xx = np.mgrid[0 : cloth.shape[0], 0 : cloth.shape[1]].astype(np.float32)
weave = 1 + 0.035 * np.sin(xx * 2.4) * np.sin(yy * 2.4)
period = fw / 5.5
folds = 1 + 0.16 * np.sin(2 * np.pi * xx / period + 0.6 * np.sin(yy / (0.7 * fh)))
wave_x = xx + 0.012 * fw * np.sin(2 * np.pi * xx / period + 1.2)
warped = np.stack([ndi.map_coordinates(cloth[..., c], [yy, wave_x], order=1, mode="nearest") for c in range(3)], -1)
cloth = warped * (weave * folds)[..., None]
fringe_mask = np.zeros(cloth.shape[:2], bool)
fringe_mask[:fh] = True
fringe_mask[fh:] = cloth[fh:].sum(-1) > 0.02
# scene: dark wall, pole on top, banner hanging, soft shadow
side = int(0.12 * fw)
SH, SW = top_gap + pole_h + cloth.shape[0] + int(0.08 * fh), fw + 2 * side
scene = r.background(SH, SW, (0.10, 0.07, 0.06), (0.04, 0.03, 0.03), (0.4, 0.25))
alpha = np.zeros((SH, SW), np.float32)
y0 = top_gap + pole_h
alpha[y0 : y0 + cloth.shape[0], side : side + fw] = fringe_mask
shadow = ndi.gaussian_filter(ndi.shift(alpha, (25, 18), order=0), 20)
scene = scene * (1 - 0.6 * shadow)[..., None]
region = scene[y0 : y0 + cloth.shape[0], side : side + fw]
region[fringe_mask] = cloth[fringe_mask]
# gold pole with a round shine, longer than the cloth
py = np.arange(pole_h)[:, None]
shine = 0.55 + 0.6 * np.sin(np.pi * (py + 0.5) / pole_h) ** 3
scene[top_gap : top_gap + pole_h, side - int(0.04 * fw) : side + fw + int(0.04 * fw)] = GOLD * shine[..., None]
save(scene, "b8_banner.jpg")
