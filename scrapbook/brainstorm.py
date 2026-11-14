"""Brainstorm variants of the tilted slab, no text: day, night, and an A5 print layout.

Usage: python scrapbook/brainstorm.py OUT_DIR
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # render.py is one folder up
import render as r  # pylint: disable=wrong-import-position


def background_soft(hh, ww, c_top, c_bottom, warm, vignette=0.25):
    y, x = np.mgrid[0:hh, 0:ww].astype(np.float32)
    g = np.clip(0.6 * y / hh + 0.4 * x / ww, 0, 1)[..., None]
    bg = np.array(c_top) * (1 - g) + np.array(c_bottom) * g
    spot = np.exp(-(((x / ww - 0.3) ** 2 + (y / hh - 0.2) ** 2) / (2 * 0.3**2)))[..., None]
    bg = bg + 0.06 * spot * np.array(warm)
    vign = 1 - vignette * np.clip(np.hypot(x / ww - 0.5, y / hh - 0.5) / 0.75, 0, 1) ** 2
    return bg * vign[..., None]


def pad_to_ratio(canvas, alpha, ratio, margin=0.07):
    # Crop to the slab plus a margin, then pad with empty space to width / height = ratio.
    rows, cols = np.nonzero(alpha)
    m = int(margin * (cols.max() - cols.min()))
    r0, r1 = max(rows.min() - m, 0), rows.max() + m
    c0, c1 = max(cols.min() - m, 0), cols.max() + m
    cv, al = canvas[r0:r1, c0:c1], alpha[r0:r1, c0:c1]
    h, w = al.shape
    if w / h < ratio:
        add = int(h * ratio) - w
        pads = ((0, 0), (add // 2, add - add // 2))
    else:
        add = int(w / ratio) - h
        pads = ((add // 2, add - add // 2), (0, 0))
    return np.pad(cv, pads + ((0, 0),)), np.pad(al, pads)


TILT = dict(tilt_deg=38, persp=0.10, lift_m_per_px=0.006, thickness=22)

# ---------------------------------------------------------------- day: high sun, natural colours, ink roads
DAY = [
    (0, (0.60, 0.66, 0.48)),
    (400, (0.70, 0.70, 0.52)),
    (1000, (0.68, 0.60, 0.46)),
    (1800, (0.62, 0.55, 0.47)),
    (2600, (0.82, 0.80, 0.77)),
    (3400, (0.97, 0.97, 0.96)),
]
day = r.surface(DAY, r.shading(315, 40), (0.50, 0.10, 0.07), 0.0, r.spotlight(r.h, r.w, 0.3, 0.25, 0.5, 0.85, 0.25))
cv, al = r.project(day, wall_rgb=(0.55, 0.46, 0.36), **TILT)
bg = background_soft(*al.shape, (0.88, 0.86, 0.81), (0.72, 0.77, 0.80), (1.0, 0.9, 0.7))
r.save(r.compose(cv, al, bg, (30, 12), grain=0.012), "b1_day.jpg")

# ---------------------------------------------------------------- night: moonlit land, roads as lights
NIGHT = [(0, (0.07, 0.08, 0.11)), (1000, (0.10, 0.11, 0.15)), (2500, (0.17, 0.18, 0.23)), (4000, (0.26, 0.27, 0.32))]
moon = r.shading(45, 25)  # moon from the north-east
flat = np.sin(np.radians(45))
relief = np.clip(1 + 2.6 * (moon - flat), 0.35, 1.6)[..., None]
land = r.ramp(r.dem2, NIGHT) * relief
lights = np.log1p(r.count)
halo = (
    1.0 * lights
    + 0.9 * ndi.gaussian_filter(lights, 1.5)
    + 0.7 * ndi.gaussian_filter(lights, 5)
    + 0.5 * ndi.gaussian_filter(lights, 15)
)
glow = (1 - np.exp(-1.8 * halo))[..., None]
warm = np.stack([np.clip(1.5 * glow[..., 0], 0, 1), np.clip(1.3 * glow[..., 0] - 0.1, 0, 1), np.clip(2.0 * glow[..., 0] - 1.1, 0, 1)], -1)
night = 1 - (1 - land) * (1 - warm)
cv, al = r.project(np.clip(night, 0, 1), wall_rgb=(0.05, 0.06, 0.08), **TILT)
bg = r.background(*al.shape, (0.04, 0.05, 0.09), (0.01, 0.015, 0.03), (0.3, 0.2))
r.save(r.compose(cv, al, bg, (30, 12), grain=0.014), "b2_night.jpg")

# ---------------------------------------------------------------- A5 print: dusk theme, 210 x 148 mm at 300 dpi
dusk = r.surface(r.EARTH, r.shading(315, 20), (0.96, 0.93, 0.86), 0.35, r.spotlight(r.h, r.w, 0.30, 0.25, 0.45))
cv, al = r.project(dusk, wall_rgb=(0.24, 0.14, 0.10), **TILT)
cv, al = pad_to_ratio(cv, al, 210 / 148)
bg = r.background(*al.shape, (0.20, 0.15, 0.09), (0.09, 0.13, 0.15), (0.32, 0.22))
img = Image.fromarray(r.compose(cv, al, bg, (30, 12))).resize((2480, 1748), Image.LANCZOS)
img.save(r.OUT / "b3_a5_landscape_300dpi.jpg", quality=92, dpi=(300, 300))
r.log(f"saved b3_a5_landscape_300dpi.jpg {img.size} (A5 at 300 dpi)")

# ---------------------------------------------------------------- electric: neon rose and cyan on a near-black violet
ROSE, CYAN = np.array([0.93, 0.42, 0.58]), np.array([0.22, 0.84, 0.86])
VIOLET_LAND = [(0, (0.12, 0.09, 0.17)), (900, (0.16, 0.15, 0.30)), (2200, (0.24, 0.30, 0.52)), (3800, (0.40, 0.48, 0.70))]
shade_e = r.shading(300, 22)
relief = np.clip(1 + 2.4 * (shade_e - flat), 0.35, 1.6)[..., None]
land = r.ramp(r.dem2, VIOLET_LAND) * relief
yy, xx = np.mgrid[0 : r.h, 0 : r.w].astype(np.float32)
mix = np.clip(0.55 * xx / r.w + 0.45 * yy / r.h, 0, 1)[..., None]  # rose in the north-west, cyan in the south-east
neon = ROSE * (1 - mix) + CYAN * mix
lights = np.log1p(r.count)
halo = 1.0 * lights + 1.2 * ndi.gaussian_filter(lights, 1.5) + 1.0 * ndi.gaussian_filter(lights, 5) + 0.8 * ndi.gaussian_filter(lights, 14)
g = (1 - np.exp(-2.0 * halo))[..., None]
core = 0.6 * np.clip(3.0 * g - 2.4, 0, 1)  # white only at the busiest junctions
electric = 1 - (1 - 0.8 * land) * (1 - np.clip(1.25 * neon * g + core, 0, 1))
cv, al = r.project(np.clip(electric, 0, 1), wall_rgb=(0.10, 0.08, 0.16), **TILT)
bg = r.background(*al.shape, (0.11, 0.07, 0.13), (0.05, 0.06, 0.13), (0.3, 0.2))
r.save(r.compose(cv, al, bg, (30, 12), grain=0.014), "b4_electric.jpg")
