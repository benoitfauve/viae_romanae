"""Annotated poster: the tilted slab with an explanation, key facts and credits, plus a square version.

Usage: python poster.py OUT_DIR
Writes poster.jpg (electric theme, 3000 px), square.jpg (electric) and square_alt.jpg (dusk), 1080 x 1080.
Every number on the poster is computed here from the same Itiner-e export that is drawn.
"""

import json
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

import render as r

TILT = dict(tilt_deg=38, persp=0.10, lift_m_per_px=0.006, thickness=22)
AVENIR, DIDOT = "/System/Library/Fonts/Avenir Next.ttc", "/System/Library/Fonts/Supplemental/Didot.ttc"
TITLE, SUBTITLE = "V I A E   R O M A N A E", "Records of Roman roads over centuries"
URL = "github.com/benoitfauve/viae_romanae"
SQUARE = 1080  # px, the usual size for a square post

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
    return f"{-y} BCE" if y < 0 else f"AD {y}"  # no-break space: never "AD" at a line end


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
BLURB = (
    "The Itiner-e team's records of Roman roads are all drawn here at once. Some routes are older than Rome's rule: "
    f"the earliest start dates, {era(min(years))}, are on the Black Sea coast. Others date from after Rome fell in the "
    f"west: the latest, {era(max(years))}, are in the Balkans. Most have no date, and nine in ten are conjectured: "
    "known roads whose exact course is less well documented."
)
CREDITS = [
    f"ROADS: ITINER-E (BRUGHMANS, DE SOTO, PAŽOUT, BJERREGAARD VAHLSTRUP AND CONTRIBUTORS), EXPORT OF {export_date.upper()}, CC BY 4.0",
    "ELEVATION: TERRARIUM TILES (MAPZEN; SRTM, GMTED2010, ETOPO1) · IDEA: TERENCE TEO'S 2023 MAP, MADE WITH RAYSHADER",
    "CERTAINTY LEVELS AS DEFINED BY ITINER-E (DATA FIELD DESCRIPTION, ZENODO 17122148)",
]
SHORT_CREDIT = "Roads: Itiner-e, CC BY 4.0 · Elevation: Mapzen terrain tiles"


# ---------------------------------------------------------------- the map, every road in one style
FLAT = math.sin(math.radians(45))
core = ndi.binary_dilation(r.count > 0, iterations=1).astype(np.float32)


def dusk_surface():
    relief = np.clip(1 + 2.6 * (r.shading(315, 20) - FLAT), 0.35, 1.6)[..., None]
    col = r.ramp(r.dem2, r.EARTH) * relief
    a = np.clip(0.85 * core + 0.3 * ndi.gaussian_filter(core, 3), 0, 1)[..., None]
    col = col * (1 - a) + np.array([0.96, 0.93, 0.86]) * a
    return np.clip(col * r.spotlight(r.h, r.w, 0.30, 0.25, 0.45)[..., None], 0, 1)


def electric_glow():
    """Road light, 0 to 1: the lines, their halo, and more where roads meet."""
    lights = np.log1p(r.count)
    halo = lights + 1.2 * ndi.gaussian_filter(lights, 1.5) + ndi.gaussian_filter(lights, 5) + 0.8 * ndi.gaussian_filter(lights, 14)
    return 1 - np.exp(-2.0 * halo)


def electric_surface():
    # neon rose in the north-west to cyan in the south-east, on near-black violet land
    land_stops = [(0, (0.12, 0.09, 0.17)), (900, (0.16, 0.15, 0.30)), (2200, (0.24, 0.30, 0.52)), (3800, (0.40, 0.48, 0.70))]
    relief = np.clip(1 + 2.4 * (r.shading(300, 22) - FLAT), 0.35, 1.6)[..., None]
    land = r.ramp(r.dem2, land_stops) * relief
    yy, xx = np.mgrid[0 : r.h, 0 : r.w].astype(np.float32)
    mix = np.clip(0.55 * xx / r.w + 0.45 * yy / r.h, 0, 1)[..., None]
    neon = np.array([0.93, 0.42, 0.58]) * (1 - mix) + np.array([0.22, 0.84, 0.86]) * mix
    g = electric_glow()[..., None]
    white = 0.6 * np.clip(3.0 * g - 2.4, 0, 1)  # white only at the busiest junctions
    return np.clip(1 - (1 - 0.8 * land) * (1 - np.clip(1.25 * neon * g + white, 0, 1)), 0, 1)


THEMES = {  # surface, wall, background (top, bottom, warm spot), grain, text, muted, accent, rule
    "dusk": dict(
        surface=dusk_surface, wall=(0.24, 0.14, 0.10), bg=((0.20, 0.15, 0.09), (0.09, 0.13, 0.15), (0.32, 0.22)),
        grain=0.018, txt=(236, 228, 212), muted=(178, 168, 150), accent=(222, 170, 90), rule=(90, 82, 70),
    ),
    "electric": dict(
        surface=electric_surface, wall=(0.10, 0.08, 0.16), bg=((0.11, 0.07, 0.13), (0.05, 0.06, 0.13), (0.3, 0.2)),
        grain=0.014, txt=(234, 230, 244), muted=(168, 160, 192), accent=(238, 118, 160), rule=(78, 68, 100),
    ),
}


def font(size, i=7):
    return ImageFont.truetype(AVENIR, int(size), index=i)


def wrap(d, text, fnt, width):
    words, lines, cur = [w_ for w_ in text.split(" ") if w_], [], ""  # split on plain spaces only
    for w_ in words:
        if d.textlength((cur + " " + w_).strip(), font=fnt) > width:
            lines.append(cur)
            cur = w_
        else:
            cur = (cur + " " + w_).strip()
    return lines + [cur]


# ---------------------------------------------------------------- the poster
def poster(t, canvas, alpha):
    band = int(0.45 * canvas.shape[0])  # room for the text; the image is cropped to the text at the end
    map_bottom = np.nonzero(alpha.any(axis=1))[0].max()
    canvas = np.pad(canvas, ((0, band), (0, 0), (0, 0)))
    alpha = np.pad(alpha, ((0, band), (0, 0)))
    img = Image.fromarray(r.compose(canvas, alpha, r.background(*alpha.shape, *t["bg"]), (30, 12), t["grain"]))

    OUT_W = 3000
    k = OUT_W / img.width
    img = img.resize((OUT_W, int(img.height * k)), Image.LANCZOS)
    d = ImageDraw.Draw(img)
    W_ = img.width
    pad = int(0.035 * W_)
    fb, fs = font(0.0105 * W_), font(0.0092 * W_)
    lh = 0.0165 * W_

    def para(x, y, lines, fnt, fill, gap=lh):
        for line in lines:
            d.text((x, y), line, font=fnt, fill=fill)
            y += gap
        return y

    # title, top left
    d.text((pad, pad), TITLE, font=ImageFont.truetype(DIDOT, int(0.034 * W_)), fill=t["txt"])
    d.text((pad, pad + 0.05 * W_), SUBTITLE, font=font(0.0115 * W_, 4), fill=t["muted"])

    # bottom band, left: what you see
    cw = 0.62 * (W_ - 2 * pad)
    y = para(pad, int(map_bottom * k + 0.045 * W_), ["Not a snapshot."], font(0.0135 * W_, 2), t["accent"], 0.024 * W_)
    end1 = para(pad, y, wrap(d, BLURB, fb, cw - 0.03 * W_), fb, t["txt"])

    # context: top right, in the empty corner above the eastern provinces
    cx0, ctw = 0.60 * W_, W_ - pad - 0.60 * W_
    y = para(cx0, pad, ["Context"], font(0.0125 * W_, 2), t["accent"], 0.022 * W_)
    lc = 0.0138 * W_
    for fact, level in FACTS:
        x = cx0 + level * 0.022 * W_
        d.text((x, y), "–" if level else "•", font=fs, fill=t["accent"])
        y = para(x + 0.016 * W_, y, wrap(d, fact, fs, ctw - 0.016 * W_ - level * 0.022 * W_), fs, t["txt"] if level == 0 else t["muted"], lc)
        y += 0.25 * lc

    # credits, bottom line
    fc, fu = font(0.0072 * W_, 5), font(0.0085 * W_, 5)
    yc = end1 + 0.03 * W_
    d.line((pad, yc - 0.012 * W_, W_ - pad, yc - 0.012 * W_), fill=t["rule"], width=2)
    d.text((W_ - pad - d.textlength(URL, font=fu), yc), URL, font=fu, fill=t["txt"])
    for line in CREDITS:
        d.text((pad, yc), line, font=fc, fill=t["muted"])
        yc += 0.012 * W_
    return img.crop((0, 0, W_, int(yc + pad)))


# ---------------------------------------------------------------- square: map, title and one credit line
def resize_float(a, size):
    if a.ndim == 2:
        return np.asarray(Image.fromarray(a.astype(np.float32), "F").resize(size, Image.LANCZOS))
    return np.stack([resize_float(a[..., i], size) for i in range(a.shape[2])], -1)


def square(t, canvas, alpha, W=SQUARE):
    rows, cols = np.nonzero(alpha)
    canvas = canvas[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    alpha = alpha[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    mh, mw = alpha.shape
    m = int(0.045 * W)

    # title, top left, 62% of the width
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    ts = 100 * 0.62 * W / probe.textlength(TITLE, font=ImageFont.truetype(DIDOT, 100))
    f_title, f_sub, f_small = ImageFont.truetype(DIDOT, int(ts)), font(0.42 * ts, 4), font(0.0125 * W, 5)

    # map centred in the space between the title and the footer
    top, bottom = m + 1.8 * ts + 0.5 * m, W - m - 2.6 * f_small.size
    s = min((W - 2 * m) / mw, (bottom - top) / mh)
    size = (int(mw * s), int(mh * s))
    X, Y = int((W - size[0]) / 2), int(top + (bottom - top - size[1]) / 2)
    big_c, big_a = np.zeros((W, W, 3), np.float32), np.zeros((W, W), np.float32)
    big_c[Y : Y + size[1], X : X + size[0]] = resize_float(canvas, size)
    big_a[Y : Y + size[1], X : X + size[0]] = np.clip(resize_float(alpha, size), 0, 1)
    shadow = (max(int(30 * s), 2), max(int(12 * s), 1))
    img = Image.fromarray(r.compose(big_c, big_a, r.background(W, W, *t["bg"]), shadow, 0.6 * t["grain"]))

    d = ImageDraw.Draw(img)
    d.text((m, m), TITLE, font=f_title, fill=t["txt"])
    d.text((m, m + 1.2 * ts), SUBTITLE, font=f_sub, fill=t["muted"])
    yb = W - m - f_small.size
    d.text((m, yb), SHORT_CREDIT, font=f_small, fill=t["muted"])
    d.text((W - m - d.textlength(URL, font=f_small), yb), URL, font=f_small, fill=t["txt"])
    return img


def slab(t):
    canvas, alpha = r.project(t["surface"](), wall_rgb=t["wall"], **TILT)
    r.log(f"slab {alpha.shape}")
    return canvas, alpha


def save(img, name):
    img.save(r.OUT / name, quality=90)
    r.log(f"saved {name} {img.size}")


def main():
    electric = slab(THEMES["electric"])
    save(poster(THEMES["electric"], *electric), "poster.jpg")
    save(square(THEMES["electric"], *electric), "square.jpg")
    save(square(THEMES["dusk"], *slab(THEMES["dusk"])), "square_alt.jpg")

    for line, _ in FACTS:
        print(" ", line)


if __name__ == "__main__":
    main()
