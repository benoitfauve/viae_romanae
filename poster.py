"""Annotated poster: the tilted dusk slab with an explanation, key facts and credits.

Usage: python poster.py OUT_DIR
Every number on the poster is computed here from the same Itiner-e export that is drawn.
"""

import json
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

import render as r

TILT = dict(tilt_deg=38, persp=0.10, lift_m_per_px=0.006, thickness=22)
CREAM = np.array([0.96, 0.93, 0.86])
TXT, MUTED, ACCENT = (236, 228, 212), (178, 168, 150), (222, 170, 90)
AVENIR, DIDOT = "/System/Library/Fonts/Avenir Next.ttc", "/System/Library/Fonts/Supplemental/Didot.ttc"

# ---------------------------------------------------------------- facts, from the export
feats = [json.loads(l) for l in r.ITINERE.open(encoding="utf-8")]
roads = [f for f in feats if f["properties"]["type"] in r.ROAD_TYPES]
P = [f["properties"] for f in roads]
km = lambda L: sum(p.get("_lengthInKm") or 0 for p in L)  # noqa: E731
total = km(P)
main_km = km([p for p in P if p["type"] == "Main Road"])
share = {c: km([p for p in P if p.get("segmentCertainty") == c]) / total for c in ("Certain", "Conjectured", "Hypothetical")}
known = lambda v: v not in (None, 0, 9999)  # noqa: E731
n_start = sum(1 for p in P if known(p.get("lowerDate")))
n_period = sum(1 for p in P if p.get("constructionPeriod"))
years = [p["lowerDate"] for p in P if known(p.get("lowerDate"))]
export_date = r.ITINERE.stem.split("-")[-1]
export_date = f"{int(export_date[6:])} {['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][int(export_date[4:6]) - 1]} {export_date[:4]}"


def era(y):
    return f"{-y}\u00a0BCE" if y < 0 else f"AD\u00a0{y}"  # no-break space: never "AD" at a line end


FACTS = [  # (text, indent level)
    (f"{total:,.0f} km of roads in {len(roads):,} segments", 0),
    (f"{main_km:,.0f} km main roads, {total - main_km:,.0f} km secondary", 0),
    ("How sure each road is, as a share of the length:", 0),
    (f"Certain, {100 * share['Certain']:.1f}%: well documented, placed within 50 m in mountains, 200 m in plains", 1),
    (f"Conjectured, {100 * share['Conjectured']:.0f}%: known road, course less well documented", 1),
    (f"Hypothetical, {100 * share['Hypothetical']:.1f}%: not located, several possible tracks, or speculated", 1),
    (f"{n_start:,} segments with a start date, {n_period:,} with a construction period; the rest undated", 0),
    (f"Dates in the data run from {era(min(years))} to {era(max(years))}", 0),
]


# ---------------------------------------------------------------- the map, every road in one style
shade = r.shading(315, 20)
flat = math.sin(math.radians(45))
relief = np.clip(1 + 2.6 * (shade - flat), 0.35, 1.6)[..., None]
col = r.ramp(r.dem2, r.EARTH) * relief
core = ndi.binary_dilation(r.count > 0, iterations=1).astype(np.float32)
a = np.clip(0.85 * core + 0.3 * ndi.gaussian_filter(core, 3), 0, 1)[..., None]
col = col * (1 - a) + CREAM * a
col = np.clip(col * r.spotlight(r.h, r.w, 0.30, 0.25, 0.45)[..., None], 0, 1)
canvas, alpha = r.project(col, wall_rgb=(0.24, 0.14, 0.10), **TILT)

# room for the text: a band at the bottom
band = int(0.45 * canvas.shape[0])  # generous; the image is cropped to the text at the end
map_bottom = np.nonzero(alpha.any(axis=1))[0].max()
canvas = np.pad(canvas, ((0, band), (0, 0), (0, 0)))
alpha = np.pad(alpha, ((0, band), (0, 0)))
bg = r.background(*alpha.shape, (0.20, 0.15, 0.09), (0.09, 0.13, 0.15), (0.32, 0.22))
img = Image.fromarray(r.compose(canvas, alpha, bg, (30, 12)))
r.log(f"map composed {img.size}")

# ---------------------------------------------------------------- text, at the final size
OUT_W = 3000
k = OUT_W / img.width
img = img.resize((OUT_W, int(img.height * k)), Image.LANCZOS)
d = ImageDraw.Draw(img)
W_, H_ = img.size
f = lambda size, i=7: ImageFont.truetype(AVENIR, int(size), index=i)  # noqa: E731
pad = int(0.035 * W_)

# title, top left
d.text((pad, pad), "V I A E   R O M A N A E", font=ImageFont.truetype(DIDOT, int(0.034 * W_)), fill=TXT)
d.text((pad, pad + 0.05 * W_), "Records of Roman roads over centuries", font=f(0.0115 * W_, 4), fill=MUTED)

# bottom band: two columns
y0 = int(map_bottom * k + 0.045 * W_)
cw = 0.62 * (W_ - 2 * pad)
col1 = pad
fb, fs = f(0.0105 * W_), f(0.0092 * W_)
lh = 0.0165 * W_


def para(x, y, lines, font, fill, gap=lh):
    for line in lines:
        d.text((x, y), line, font=font, fill=fill)
        y += gap
    return y


def wrap(text, font, width):
    words, lines, cur = [w_ for w_ in text.split(" ") if w_], [], ""  # split on plain spaces only
    for w_ in words:
        if d.textlength((cur + " " + w_).strip(), font=font) > width:
            lines.append(cur)
            cur = w_
        else:
            cur = (cur + " " + w_).strip()
    return lines + [cur]


# column 1: what you see
y = para(col1, y0, ["Not a snapshot."], f(0.0135 * W_, 2), ACCENT, 0.024 * W_)
blurb = (
    "The Itiner-e team's records of Roman roads are all drawn here at once. Some routes are older than Rome's rule: "
    f"the earliest start dates, {era(min(years))}, are on the Black Sea coast. Others date from after Rome fell in the "
    f"west: the latest, {era(max(years))}, are in the Balkans. Most have no date, and nine in ten are conjectured: "
    "known roads whose exact course is less well documented."
)
y = para(col1, y, wrap(blurb, fb, cw - 0.03 * W_), fb, TXT)
end1 = y
# context: top right, in the empty corner above the eastern provinces
cx0, ctw = 0.60 * W_, W_ - pad - 0.60 * W_
y = para(cx0, pad, ["Context"], f(0.0125 * W_, 2), ACCENT, 0.022 * W_)
lc = 0.0138 * W_
for fact, level in FACTS:
    x = cx0 + level * 0.022 * W_
    d.text((x, y), "–" if level else "•", font=fs, fill=ACCENT)
    y = para(x + 0.016 * W_, y, wrap(fact, fs, ctw - 0.016 * W_ - level * 0.022 * W_), fs, TXT if level == 0 else MUTED, lc)
    y += 0.25 * lc

# credits, bottom line
credits = [
    f"ROADS: ITINER-E (BRUGHMANS, DE SOTO, PAŽOUT, BJERREGAARD VAHLSTRUP AND CONTRIBUTORS), EXPORT OF {export_date.upper()}, CC BY 4.0",
    "ELEVATION: TERRARIUM TILES (MAPZEN; SRTM, GMTED2010, ETOPO1) · IDEA: TERENCE TEO'S 2023 MAP, MADE WITH RAYSHADER",
    "CERTAINTY LEVELS AS DEFINED BY ITINER-E (DATA FIELD DESCRIPTION, ZENODO 17122148)",
]
fc = f(0.0072 * W_, 5)
yc = end1 + 0.03 * W_
d.line((pad, yc - 0.012 * W_, W_ - pad, yc - 0.012 * W_), fill=(90, 82, 70), width=2)
url = "github.com/benoitfauve/viae_romanae"
fu = f(0.0085 * W_, 5)
d.text((W_ - pad - d.textlength(url, font=fu), yc), url, font=fu, fill=TXT)
for line in credits:
    d.text((pad, yc), line, font=fc, fill=MUTED)
    yc += 0.012 * W_

img = img.crop((0, 0, W_, int(yc + pad)))
img.save(r.OUT / "poster_dusk.jpg", quality=90)
r.log(f"saved poster_dusk.jpg {img.size}")
for line, _ in FACTS:
    print(" ", line)
