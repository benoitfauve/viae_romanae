"""Vintage printed-atlas style: stepped elevation tints, halftone slopes, sand stipple, water lines,
red main roads, brown secondary roads, dashed hypothetical roads, graticule, spaced region names.

Usage: python scrapbook/vintage.py OUT_DIR
City positions: Pleiades (pleiades.stoa.org, CC BY 3.0).
"""

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # render.py is one folder up
import render as r  # pylint: disable=wrong-import-position

RNG = np.random.default_rng(3)
OUT_W = 3600
PAPER = np.array([0.95, 0.92, 0.82])
BROWN = (96, 58, 40)
RED = (200, 52, 40)
BLUE_INK = (60, 100, 150)
SERIF = "/System/Library/Fonts/Supplemental/Baskerville.ttc"

CITIES = [  # tier-1 cities, positions from Pleiades
    ("Roma", 12.49, 41.89), ("Constantinopolis", 28.97, 41.01), ("Lutetia", 2.35, 48.85), ("Londinium", -0.09, 51.51),
    ("Carthago", 10.32, 36.85), ("Alexandria", 29.91, 31.20), ("Antiochia", 36.18, 36.22), ("Lugdunum", 4.82, 45.76),
    ("Mediolanum", 9.19, 45.46), ("Augusta Treverorum", 6.38, 49.75), ("Eboracum", -1.08, 53.96), ("Tarraco", 1.26, 41.12),
    ("Emerita Augusta", -6.34, 38.92), ("Corduba", -4.78, 37.88), ("Thessalonica", 22.95, 40.63), ("Athenae", 23.72, 37.97),
    ("Ephesus", 27.34, 37.94), ("Aquileia", 13.37, 45.77), ("Sirmium", 19.61, 44.97), ("Colonia Agrippina", 6.96, 50.94),
    ("Massilia", 5.38, 43.30), ("Hierosolyma", 35.23, 31.78), ("Ancyra", 32.86, 39.94), ("Caesarea Maritima", 34.89, 32.50),
    ("Gades", -6.29, 36.53), ("Burdigala", -0.58, 44.84), ("Cenabum", 1.91, 47.90), ("Autricum", 1.49, 48.45),
    ("Durocortorum", 4.03, 49.25), ("Narbo Martius", 3.00, 43.18), ("Tolosa", 1.44, 43.60), ("Vienna", 4.88, 45.52),
    ("Arelate", 4.63, 43.68),
]
REGIONS = [  # approximate positions, for labels only
    ("BRITANNIA", -2.5, 52.6), ("GALLIA", 2.2, 47.0), ("HISPANIA", -4.5, 40.0), ("ITALIA", 13.5, 42.6),
    ("DACIA", 24.0, 46.0), ("THRACIA", 26.0, 42.4), ("ASIA", 29.5, 38.8), ("CAPPADOCIA", 36.0, 39.0),
    ("SYRIA", 38.0, 35.0), ("AEGYPTUS", 31.0, 27.5), ("AFRICA", 9.5, 34.6), ("MAURETANIA", -2.5, 33.6),
    ("CYRENAICA", 21.0, 31.3), ("ILLYRICUM", 17.8, 44.0),
]
SEAS = [("MARE INTERNUM", 18.0, 35.6), ("PONTUS EUXINUS", 34.0, 43.4), ("OCEANUS", -6.0, 46.3)]

# ---------------------------------------------------------------- raster layers on the analysis grid
dem, land, empire = r.dem2, r.dem2 > 0, r.mask
h, w = dem.shape
row_lat = np.degrees(np.arctan(np.sinh((r.top - (np.arange(r.H) + 0.5) * (r.top - r.bottom) / r.H) / r.R)))[r.r0 : r.r1]
LAT = np.repeat(row_lat[:, None], w, axis=1)

# stepped tints, like a printed layer-coloured map
bounds = [200, 500, 1000, 2000]
tints = np.array([
    (0.80, 0.87, 0.77),  # below 200 m: pale green
    (0.95, 0.92, 0.80),  # 200-500: cream
    (0.91, 0.83, 0.69),  # 500-1000: light tan
    (0.86, 0.71, 0.64),  # 1000-2000: pink-brown
    (0.78, 0.58, 0.56),  # above 2000: rose
])
band = np.digitize(dem, bounds)
col = tints[band]
col = np.stack([ndi.gaussian_filter(col[..., c], 0.8) for c in range(3)], -1)
# land beyond the empire: faded towards the paper
outside = land & ~empire
col[outside] = 0.45 * col[outside] + 0.55 * PAPER

# halftone slopes: a 45-degree dot screen, dots where the slope faces away from the light
shade = r.shading(315, 35)
dark = np.clip((math.sin(math.radians(45)) - shade) * 3.0, 0, 1)
yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
period = 4.0
u, v = (xx + yy) / math.sqrt(2), (xx - yy) / math.sqrt(2)
screen = 0.5 + 0.25 * (np.cos(2 * np.pi * u / period) + np.cos(2 * np.pi * v / period))
dots = (dark > screen) & land
col[dots] = col[dots] * 0.78

# sand stipple: low, dry land in the south (deserts of Africa, Syria, Arabia)
sand = land & (dem < 800) & (LAT < 33.5)
stipple = sand & (RNG.random((h, w)) < 0.05)
col[stipple] = col[stipple] * 0.55

# sea: pale blue with water lines along the coast
water = ~land
col[water] = np.array([0.83, 0.90, 0.92])
dist = ndi.distance_transform_edt(water)
for d_, a_ in [(4, 0.55), (9, 0.4), (16, 0.28), (26, 0.18)]:
    line = water & (np.abs(dist - d_) < 0.7)
    col[line] = col[line] * (1 - a_) + np.array([0.45, 0.62, 0.75]) * a_

# paper grain and a slightly uneven print
grain = 1 + 0.025 * ndi.gaussian_filter(RNG.normal(0, 1, (h, w)), 1.2) * 1.2 + 0.02 * ndi.gaussian_filter(RNG.normal(0, 1, (h, w)), 40) * 40
col = np.clip(col * grain[..., None], 0, 1)

img = Image.fromarray((col * 255).astype(np.uint8)).resize((OUT_W, int(h * OUT_W / w)), Image.LANCZOS)
d = ImageDraw.Draw(img)
W_, H_ = img.size
k = OUT_W / w
r.log(f"base {W_} x {H_}")

# ---------------------------------------------------------------- vector layers at print size
to_merc = Transformer.from_crs(4326, 3857, always_xy=True)


def px(x, y):
    # Web Mercator metres to output pixels
    return ((x - r.left) / (r.right - r.left) * r.W - r.c0) * k, ((r.top - y) / (r.top - r.bottom) * r.H - r.r0) * k


def ll(lon, lat):
    return px(*to_merc.transform(lon, lat))


# graticule every 5 degrees
for lon in range(-15, 55, 5):
    pts = [ll(lon, lat) for lat in np.linspace(15, 62, 60)]
    d.line(pts, fill=(150, 110, 90), width=2)
for lat in range(20, 65, 5):
    pts = [ll(lon, lat) for lon in np.linspace(-20, 60, 80)]
    d.line(pts, fill=(150, 110, 90), width=2)


def lines_of(geom):
    return [list(g.coords) for g in getattr(geom, "geoms", [geom])]


def dashed(pts, on=14, off=10, **kw):
    acc, draw_on, seg = 0.0, True, [pts[0]]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        pos = 0.0
        while pos < L:
            step = min((on if draw_on else off) - acc, L - pos)
            pos += step
            acc += step
            p = (x0 + (x1 - x0) * pos / L, y0 + (y1 - y0) * pos / L)
            if draw_on:
                seg.append(p)
            if acc >= (on if draw_on else off) - 1e-6:
                if draw_on and len(seg) > 1:
                    d.line(seg, **kw)
                draw_on, acc, seg = not draw_on, 0.0, [p]
    if draw_on and len(seg) > 1:
        d.line(seg, **kw)


roads = r.roads
cert = roads["segmentCertainty"]
for _, row in roads[(roads["type"] == "Secondary Road") & (cert != "Hypothetical")].iterrows():
    for line in lines_of(row.geometry):
        d.line([px(x, y) for x, y, *_ in line], fill=BROWN, width=2)
for _, row in roads[cert == "Hypothetical"].iterrows():
    for line in lines_of(row.geometry):
        dashed([px(x, y) for x, y, *_ in line], fill=BROWN, width=2)
for _, row in roads[(roads["type"] == "Main Road") & (cert != "Hypothetical")].iterrows():
    for line in lines_of(row.geometry):
        d.line([px(x, y) for x, y, *_ in line], fill=RED, width=4, joint="curve")
r.log("roads drawn")

# cities: small open circles and serif names
fc = ImageFont.truetype(SERIF, 30)
for name, lon, lat in CITIES:
    x, y = ll(lon, lat)
    d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(250, 245, 230), outline=(40, 30, 25), width=3)
    d.text((x + 11, y - 18), name, font=fc, fill=(35, 28, 24), stroke_width=3, stroke_fill=(246, 238, 216))


def spaced_text(text, lon, lat, size, fill, italic=False):
    font = ImageFont.truetype(SERIF, size, index=1 if italic else 0)
    s = "  ".join(text)
    x, y = ll(lon, lat)
    tw = d.textlength(s, font=font)
    d.text((x - tw / 2, y - size / 2), s, font=font, fill=fill, stroke_width=5, stroke_fill=(244, 236, 214))


for name, lon, lat in REGIONS:
    spaced_text(name, lon, lat, 46, (70, 45, 35))
for name, lon, lat in SEAS:
    spaced_text(name, lon, lat, 44, BLUE_INK, italic=True)

# small cartouche and legend, bottom left
fx, fy = int(0.02 * W_), int(H_ - 0.12 * W_)
box = (fx, fy, fx + int(0.24 * W_), fy + int(0.098 * W_))
d.rectangle(box, fill=(246, 238, 216), outline=(70, 45, 35), width=3)
d.rectangle((box[0] + 8, box[1] + 8, box[2] - 8, box[3] - 8), outline=(70, 45, 35), width=1)
ft = ImageFont.truetype(SERIF, 58)
d.text((box[0] + 30, box[1] + 22), "V I A E   R O M A N A E", font=ft, fill=(40, 28, 22))
fl = ImageFont.truetype(SERIF, 30)
ly = box[1] + 110
for label, style in [("main road", "red"), ("secondary road", "brown"), ("hypothetical road", "dash")]:
    x0, x1 = box[0] + 34, box[0] + 130
    if style == "dash":
        dashed([(x0, ly + 16), (x1, ly + 16)], fill=BROWN, width=2)
    else:
        d.line([(x0, ly + 16), (x1, ly + 16)], fill=RED if style == "red" else BROWN, width=4 if style == "red" else 2)
    d.text((x1 + 20, ly), label, font=fl, fill=(40, 28, 22))
    ly += 44
d.text((box[0] + 34, ly + 8), "Roads: Itiner-e, CC BY 4.0 · Places: Pleiades", font=ImageFont.truetype(SERIF, 24), fill=(90, 70, 60))

img = img.resize((3000, round(img.height * 3000 / img.width)), Image.LANCZOS)  # same width as the poster
img.save(r.OUT / "vintage_atlas.jpg", quality=85)
r.log(f"saved vintage_atlas.jpg {img.size}")
