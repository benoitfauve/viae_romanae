"""Scrapbook: every style tried, one row per colour theme, one column per view.

Usage: python scrapbook/contact.py OUT_DIR
Run brainstorm_paper_banner.py with out/brainstorm and vintage.py with out as OUT_DIR first:
the last row reads their pictures. Writes OUT_DIR/scrapbook.jpg, 1600 px wide.
"""

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # render.py is one folder up
import render as r  # pylint: disable=wrong-import-position

FLAT = math.sin(math.radians(45))
AVENIR = "/System/Library/Fonts/Avenir Next.ttc"
VIEWS = [
    ("flat, from above", dict(tilt_deg=0, persp=0.0, lift_m_per_px=0.0, thickness=0)),
    ("tilted 38°", dict(tilt_deg=38, persp=0.10, lift_m_per_px=0.006, thickness=22)),
    ("steep 52°", dict(tilt_deg=52, persp=0.16, lift_m_per_px=0.010, thickness=30)),
]


def relief_of(az, alt):
    return np.clip(1 + 2.6 * (r.shading(az, alt) - FLAT), 0.35, 1.6)


lights = np.log1p(r.count)


def glow(weights, k):
    halo = sum(w * (ndi.gaussian_filter(lights, s) if s else lights) for w, s in weights)
    return (1 - np.exp(-k * halo))[..., None]


def dusk():
    return r.surface(r.EARTH, r.shading(315, 20), (0.96, 0.93, 0.86), 0.35, r.spotlight(r.h, r.w, 0.30, 0.25, 0.45))


def day():
    pal = [(0, (0.60, 0.66, 0.48)), (400, (0.70, 0.70, 0.52)), (1000, (0.68, 0.60, 0.46)), (1800, (0.62, 0.55, 0.47)), (2600, (0.82, 0.80, 0.77)), (3400, (0.97, 0.97, 0.96))]
    return r.surface(pal, r.shading(315, 40), (0.50, 0.10, 0.07), 0.0, r.spotlight(r.h, r.w, 0.3, 0.25, 0.5, 0.85, 0.25))


def night():
    pal = [(0, (0.07, 0.08, 0.11)), (1000, (0.10, 0.11, 0.15)), (2500, (0.17, 0.18, 0.23)), (4000, (0.26, 0.27, 0.32))]
    land = r.ramp(r.dem2, pal) * relief_of(45, 25)[..., None]
    g = glow([(1.0, 0), (0.9, 1.5), (0.7, 5), (0.5, 15)], 1.8)[..., 0]
    warm = np.stack([np.clip(1.5 * g, 0, 1), np.clip(1.3 * g - 0.1, 0, 1), np.clip(2.0 * g - 1.1, 0, 1)], -1)
    return np.clip(1 - (1 - land) * (1 - warm), 0, 1)


def electric():
    pal = [(0, (0.12, 0.09, 0.17)), (900, (0.16, 0.15, 0.30)), (2200, (0.24, 0.30, 0.52)), (3800, (0.40, 0.48, 0.70))]
    land = r.ramp(r.dem2, pal) * relief_of(300, 22)[..., None]
    yy, xx = np.mgrid[0 : r.h, 0 : r.w].astype(np.float32)
    mix = np.clip(0.55 * xx / r.w + 0.45 * yy / r.h, 0, 1)[..., None]
    neon = np.array([0.93, 0.42, 0.58]) * (1 - mix) + np.array([0.22, 0.84, 0.86]) * mix
    g = glow([(1.0, 0), (1.2, 1.5), (1.0, 5), (0.8, 14)], 2.0)
    core = 0.6 * np.clip(3.0 * g - 2.4, 0, 1)
    return np.clip(1 - (1 - 0.8 * land) * (1 - np.clip(1.25 * neon * g + core, 0, 1)), 0, 1)


def red_gold():
    pal = [(0, (0.45, 0.08, 0.09)), (900, (0.52, 0.12, 0.10)), (2200, (0.62, 0.22, 0.14)), (4000, (0.78, 0.42, 0.28))]
    land = r.ramp(r.dem2, pal) * relief_of(315, 20)[..., None]
    g = glow([(1.0, 0), (0.8, 1.5), (0.5, 5), (0.3, 14)], 1.8)
    light = r.spotlight(r.h, r.w, 0.30, 0.25, 0.5, 0.65, 0.5)[..., None]
    return np.clip((1 - (1 - land) * (1 - np.clip(np.array([1.0, 0.78, 0.30]) * g, 0, 1))) * light, 0, 1)


def gold_leaf():
    rel = relief_of(315, 20)
    stops = [(0.30, (0.30, 0.18, 0.05)), (0.8, (0.62, 0.44, 0.15)), (1.1, (0.86, 0.66, 0.28)), (1.6, (1.0, 0.92, 0.62))]
    zs, cs = np.array([s[0] for s in stops]), np.array([s[1] for s in stops])
    leaf = np.stack([np.interp(rel, zs, cs[:, i]) for i in range(3)], -1)
    core = ndi.binary_dilation(r.count > 0, iterations=1).astype(np.float32)
    a = np.clip(0.9 * core + 0.25 * ndi.gaussian_filter(core, 2), 0, 1)[..., None]
    light = r.spotlight(r.h, r.w, 0.30, 0.25, 0.5, 0.65, 0.5)[..., None]
    return np.clip((leaf * (1 - a) + np.array([0.50, 0.05, 0.08]) * a) * light, 0, 1)


def slate_gold():
    return r.surface(r.SLATE, r.shading(290, 25), (1.0, 0.80, 0.40), 0.9, r.spotlight(r.h, r.w, 0.35, 0.3, 0.5, 0.6, 0.55))


THEMES = [  # name, surface, wall colour, background top and bottom
    ("dusk", dusk, (0.24, 0.14, 0.10), (0.20, 0.15, 0.09), (0.09, 0.13, 0.15)),
    ("day", day, (0.55, 0.46, 0.36), (0.88, 0.86, 0.81), (0.72, 0.77, 0.80)),
    ("night", night, (0.05, 0.06, 0.08), (0.04, 0.05, 0.09), (0.01, 0.015, 0.03)),
    ("electric", electric, (0.10, 0.08, 0.16), (0.11, 0.07, 0.13), (0.05, 0.06, 0.13)),
    ("red land, gold roads", red_gold, (0.24, 0.04, 0.05), (0.42, 0.06, 0.07), (0.20, 0.025, 0.04)),
    ("gold leaf, red roads", gold_leaf, (0.36, 0.22, 0.08), (0.42, 0.06, 0.07), (0.20, 0.025, 0.04)),
    ("slate, gold roads", slate_gold, (0.13, 0.15, 0.16), (0.07, 0.09, 0.11), (0.03, 0.04, 0.05)),
]

CELL_W, CELL_H, LABEL_W, HEAD_H, GAP = 900, 700, 330, 90, 16


def fit(img, w, h):
    img.thumbnail((w, h), Image.LANCZOS)
    a = np.asarray(img)
    edge = np.concatenate([a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3), a[:, :4].reshape(-1, 3), a[:, -4:].reshape(-1, 3)])
    cell = Image.new("RGB", (w, h), tuple(int(v) for v in np.median(edge, axis=0)))  # fill with the picture's own edge colour
    cell.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
    return cell


rows = []
for name, fn, wall, top, bottom in THEMES:
    col = fn()
    cells = []
    for view, params in VIEWS:
        cv, al = r.project(col, wall_rgb=wall, **params)
        rows_, cols_ = np.nonzero(al)
        m = 40
        cv = cv[max(rows_.min() - m, 0) : rows_.max() + m, max(cols_.min() - m, 0) : cols_.max() + m]
        al = al[max(rows_.min() - m, 0) : rows_.max() + m, max(cols_.min() - m, 0) : cols_.max() + m]
        bg = r.background(*al.shape, top, bottom, (0.3, 0.2))
        shadow = (30, 12) if params["thickness"] else (14, 8)
        img = Image.fromarray(r.compose(cv, al, bg, shadow))
        cells.append(fit(img, CELL_W, CELL_H))
        r.log(f"{name} / {view}")
    rows.append((name, cells))

# last row: the flat-only styles
root = Path(__file__).resolve().parents[1]
special = [
    ("paper", root / "out/brainstorm/b7_paper.jpg"),
    ("banner", root / "out/brainstorm/b8_banner.jpg"),
    ("vintage atlas", root / "out/vintage_atlas.jpg"),
]
rows.append(("flat-only styles", [fit(Image.open(p).convert("RGB"), CELL_W, CELL_H) for _, p in special]))

W = LABEL_W + len(VIEWS) * (CELL_W + GAP)
CAPTION_H = 56  # captions under the last row, so they do not cover the pictures
H = HEAD_H + len(rows) * (CELL_H + GAP) + CAPTION_H
sheet = Image.new("RGB", (W, H), (14, 13, 12))
d = ImageDraw.Draw(sheet)
fh, fl = (ImageFont.truetype(AVENIR, s, index=i) for s, i in [(34, 2), (30, 2)])
for j, (view, _) in enumerate(VIEWS):
    d.text((LABEL_W + j * (CELL_W + GAP) + 10, 28), view, font=fh, fill=(225, 210, 185))
for i, (name, cells) in enumerate(rows):
    y = HEAD_H + i * (CELL_H + GAP)
    d.text((20, y + CELL_H // 2 - 20), name, font=fl, fill=(225, 210, 185))
    for j, cell in enumerate(cells):
        sheet.paste(cell, (LABEL_W + j * (CELL_W + GAP), y))
        if i == len(rows) - 1:
            d.text((LABEL_W + j * (CELL_W + GAP) + 10, y + CELL_H + 12), special[j][0], font=fh, fill=(225, 210, 185))
out = r.OUT / "scrapbook.jpg"
sheet = sheet.resize((1600, round(sheet.height * 1600 / sheet.width)), Image.LANCZOS)
sheet.save(out, quality=85)
r.log(f"saved {out.name} {sheet.size}, {out.stat().st_size / 1e6:.1f} MB")
