"""Imperial red and gold variants of the tilted slab (colours only, no emblems).

Usage: python scrapbook/brainstorm_imperial.py OUT_DIR
"""

import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # render.py is one folder up
import render as r  # pylint: disable=wrong-import-position

TILT = dict(tilt_deg=38, persp=0.10, lift_m_per_px=0.006, thickness=22)
FLAT = math.sin(math.radians(45))
RED_TOP, RED_BOTTOM = (0.42, 0.06, 0.07), (0.20, 0.025, 0.04)
GOLD = np.array([1.0, 0.78, 0.30])

shade = r.shading(315, 20)
relief = np.clip(1 + 2.6 * (shade - FLAT), 0.35, 1.6)

# ---------------------------------------------------------------- b5: red land, gold roads
CRIMSON = [(0, (0.45, 0.08, 0.09)), (900, (0.52, 0.12, 0.10)), (2200, (0.62, 0.22, 0.14)), (4000, (0.78, 0.42, 0.28))]
land = r.ramp(r.dem2, CRIMSON) * relief[..., None]
lights = np.log1p(r.count)
halo = 1.0 * lights + 0.8 * ndi.gaussian_filter(lights, 1.5) + 0.5 * ndi.gaussian_filter(lights, 5) + 0.3 * ndi.gaussian_filter(lights, 14)
g = (1 - np.exp(-1.8 * halo))[..., None]
red_gold = 1 - (1 - land) * (1 - np.clip(GOLD * g, 0, 1))
light = r.spotlight(r.h, r.w, 0.30, 0.25, 0.5, 0.65, 0.5)[..., None]
cv, al = r.project(np.clip(red_gold * light, 0, 1), wall_rgb=(0.24, 0.04, 0.05), **TILT)
bg = r.background(*al.shape, RED_TOP, RED_BOTTOM, (0.3, 0.2))
r.save(r.compose(cv, al, bg, (30, 12), grain=0.012), "b5_red_land_gold_roads.jpg")

# ---------------------------------------------------------------- b6: gold-leaf land, red roads
# Gold leaf: the colour follows the light, not the height (dark bronze in shadow, pale gold where lit).
LEAF = [(0.30, (0.30, 0.18, 0.05)), (0.8, (0.62, 0.44, 0.15)), (1.1, (0.86, 0.66, 0.28)), (1.6, (1.0, 0.92, 0.62))]
zs = np.array([s[0] for s in LEAF])
cs = np.array([s[1] for s in LEAF])
leaf = np.stack([np.interp(relief, zs, cs[:, i]) for i in range(3)], axis=-1)
core = ndi.binary_dilation(r.count > 0, iterations=1).astype(np.float32)
a = np.clip(0.9 * core + 0.25 * ndi.gaussian_filter(core, 2), 0, 1)[..., None]
gold_red = leaf * (1 - a) + np.array([0.50, 0.05, 0.08]) * a
cv, al = r.project(np.clip(gold_red * light, 0, 1), wall_rgb=(0.36, 0.22, 0.08), **TILT)
bg = r.background(*al.shape, RED_TOP, RED_BOTTOM, (0.3, 0.2))
r.save(r.compose(cv, al, bg, (30, 12), grain=0.012), "b6_gold_land_red_roads.jpg")
