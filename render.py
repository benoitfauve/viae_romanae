"""Render the Itiner-e roads on a lit relief slab, flat or tilted, in several variants.

Usage: python render.py OUT_DIR
Downloads what it needs into ./data on the first run: the latest Itiner-e export from itiner-e.org
(road, river and sea-lane segments; only roads are drawn), saved with the download date, and 99
Terrarium elevation tiles from AWS open data. Then about 60 s. Delete data/itinere-*.ndjson to
fetch a newer export.
"""

import json
import math
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont
from rasterio.features import MergeAlg, rasterize
from rasterio.transform import from_bounds
from scipy import ndimage as ndi

DATA = Path(__file__).resolve().parent / "data"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:5.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------ data
ITINERE_URL = "https://itiner-e.org/route-segments/download"  # the live database, CC BY 4.0
USER_AGENT = "viae-romanae-render/0.1 (+https://github.com/benoitfauve/viae_romanae)"
ROAD_TYPES = {"Main Road", "Secondary Road"}


def fetch_itinere() -> Path:
    # Latest export already downloaded, else download it now (one GeoJSON feature per line).
    have = sorted(DATA.glob("itinere-*.ndjson"))
    if have:
        return have[-1]
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"itinere-{time.strftime('%Y%m%d')}.ndjson"
    log("downloading the Itiner-e export")
    tmp = path.with_suffix(".part")
    with requests.get(ITINERE_URL, stream=True, timeout=120, headers={"User-Agent": USER_AGENT}) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.rename(path)
    return path


def read_roads(path: Path) -> gpd.GeoDataFrame:
    feats = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    roads_only = [f for f in feats if f["properties"].get("type") in ROAD_TYPES]
    gdf = gpd.GeoDataFrame.from_features(roads_only, crs=4326)
    km = sum(f["properties"].get("_lengthInKm") or 0 for f in roads_only)
    log(f"{path.name}: {len(feats):,} segments, {len(gdf):,} roads, {km:,.0f} km")
    return gdf


ITINERE = fetch_itinere()


# ------------------------------------------------------------------ elevation mosaic (zoom 6)
Z = 6
R = 6378137.0
WEST, EAST, SOUTH, NORTH = -11.0, 50.0, 22.0, 58.0


def tile_xy(lon, lat, z):
    n = 2**z
    return int((lon + 180) / 360 * n), int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)


def tile(x, y):
    path = DATA / "terrain" / f"{Z}_{x}_{y}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{Z}/{x}/{y}.png"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        path.write_bytes(r.content)
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    return rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768


x0, y0 = tile_xy(WEST, NORTH, Z)
x1, y1 = tile_xy(EAST, SOUTH, Z)
dem = np.block([[tile(x, y) for x in range(x0, x1 + 1)] for y in range(y0, y1 + 1)])
world = 2 * math.pi * R
left, right = -world / 2 + world * x0 / 2**Z, -world / 2 + world * (x1 + 1) / 2**Z
top, bottom = world / 2 - world * y0 / 2**Z, world / 2 - world * (y1 + 1) / 2**Z
px_merc = (right - left) / dem.shape[1]
lat = np.degrees(np.arctan(np.sinh((top - (np.arange(dem.shape[0]) + 0.5) * px_merc) / R)))
px_ground = px_merc * np.cos(np.radians(lat))[:, None]
log(f"DEM {dem.shape}")


def hillshade(z, azimuth=315, altitude=45, exaggeration=8.0):
    dz_drow, dz_dcol = np.gradient(z * exaggeration)
    e, n = dz_dcol / px_ground, -dz_drow / px_ground
    norm = np.sqrt(e**2 + n**2 + 1)
    az, alt = np.radians(azimuth), np.radians(altitude)
    return np.clip((-e * np.cos(alt) * np.sin(az) - n * np.cos(alt) * np.cos(az) + np.sin(alt)) / norm, 0, 1)


def cast_shadow(z, azimuth=315, altitude=20, exaggeration=8.0, steps=120):
    z = np.where(z > 0, z, 0) * exaggeration
    az = np.radians(azimuth)
    dx, dy = np.sin(az), -np.cos(az)
    horizon = np.full(z.shape, -np.inf, dtype=np.float32)
    rows, cols = np.indices(z.shape)
    for k in range(1, steps + 1):
        r = np.clip(np.rint(rows + k * dy).astype(int), 0, z.shape[0] - 1)
        c = np.clip(np.rint(cols + k * dx).astype(int), 0, z.shape[1] - 1)
        horizon = np.maximum(horizon, (z[r, c] - z) / (k * px_ground))
    return (horizon < np.tan(np.radians(altitude))).astype(np.float32)


# ------------------------------------------------------------------ roads at 2x
SCALE = 2
H, W = dem.shape[0] * SCALE, dem.shape[1] * SCALE
roads = read_roads(ITINERE).to_crs(3857)
count = rasterize(
    ((g, 1) for g in roads.geometry),
    out_shape=(H, W),
    transform=from_bounds(left, bottom, right, top, W, H),
    merge_alg=MergeAlg.add,
    all_touched=True,
    dtype="float32",
)
log("roads rasterised")

# crop to the network plus a margin
rr, cc = np.nonzero(count)
pad = int(0.04 * W)
r0, r1 = max(rr.min() - pad, 0), min(rr.max() + pad, H)
c0, c1 = max(cc.min() - pad, 0), min(cc.max() + pad, W)
count = count[r0:r1, c0:c1]
dem2 = ndi.zoom(dem, SCALE, order=1)[r0:r1, c0:c1]
pxg2 = (np.repeat(px_ground, SCALE, axis=0) / SCALE)[r0:r1]
h, w = count.shape
log(f"crop {w} x {h}")

# ------------------------------------------------------------------ the empire's land: land near a road
dist_px = ndi.distance_transform_edt(count == 0)
near = dist_px * pxg2 < 45_000  # within 45 km of a road
land = dem2 > 0
mask = ndi.binary_fill_holes(ndi.binary_closing(near, iterations=6)) & land
lab, n = ndi.label(mask)
sizes = ndi.sum(mask, lab, range(1, n + 1))
mask = np.isin(lab, 1 + np.nonzero(sizes > 400)[0])  # drop specks
mask = ndi.gaussian_filter(mask.astype(np.float32), 1.5) > 0.5
log("mask")


def shading(azimuth, altitude_shadow):
    s = hillshade(dem, azimuth) * (0.55 + 0.45 * cast_shadow(dem, azimuth, altitude_shadow))
    return ndi.zoom(s, SCALE, order=1)[r0:r1, c0:c1]


# ------------------------------------------------------------------ colours
def ramp(z, stops):
    zs = np.array([s[0] for s in stops], dtype=np.float32)
    cs = np.array([s[1] for s in stops], dtype=np.float32)
    return np.stack([np.interp(z, zs, cs[:, i]) for i in range(3)], axis=-1)


EARTH = [  # elevation (m) -> colour: red-brown lowlands, grey-green hills, ochre and gold peaks
    (0, (0.36, 0.22, 0.17)),
    (250, (0.42, 0.28, 0.21)),
    (700, (0.40, 0.37, 0.31)),
    (1300, (0.37, 0.41, 0.36)),
    (1900, (0.58, 0.46, 0.24)),
    (2700, (0.80, 0.60, 0.28)),
    (4200, (0.90, 0.80, 0.58)),
]
SLATE = [  # cooler variant
    (0, (0.20, 0.24, 0.26)),
    (300, (0.26, 0.29, 0.29)),
    (900, (0.33, 0.35, 0.33)),
    (1800, (0.50, 0.47, 0.40)),
    (3000, (0.75, 0.70, 0.60)),
]


def spotlight(hh, ww, cx, cy, sigma, low=0.55, high=0.65):
    y, x = np.mgrid[0:hh, 0:ww].astype(np.float32)
    return low + high * np.exp(-(((x / ww - cx) ** 2 + (y / hh - cy) ** 2) / (2 * sigma**2)))


def surface(palette, shade, road_rgb, road_glow, light):
    flat = math.sin(math.radians(45))
    relief = np.clip(1 + 2.6 * (shade - flat), 0.35, 1.6)[..., None]
    col = ramp(dem2, palette) * relief
    core = ndi.binary_dilation(count > 0, iterations=1).astype(np.float32)
    glow = road_glow * (0.6 * ndi.gaussian_filter(core, 2) + 0.4 * ndi.gaussian_filter(core, 7))
    a = np.clip(0.85 * core + glow, 0, 1)[..., None]
    col = col * (1 - a) + np.array(road_rgb, dtype=np.float32) * a
    return np.clip(col * light[..., None], 0, 1)


# ------------------------------------------------------------------ projection: tilted slab, painter's order
def project(col, tilt_deg, persp, lift_m_per_px, thickness, wall_rgb):
    t = math.radians(tilt_deg)
    ct, st = math.cos(t), math.sin(t)
    lift = np.where(mask, np.maximum(dem2, 0), 0) * lift_m_per_px * st
    top_m, side_m = int(0.10 * h), int(0.06 * w)
    Hc = int(h * ct + thickness + 2 * top_m)
    Wc = w + 2 * side_m
    canvas = np.zeros((Hc, Wc, 3), dtype=np.float32)
    alpha = np.zeros((Hc, Wc), dtype=np.float32)
    cx = w / 2
    wall = np.array(wall_rgb, dtype=np.float32)
    for r in range(h):
        cols = np.nonzero(mask[r])[0]
        if cols.size == 0:
            continue
        s = 1 - persp * (1 - r / h)  # far rows narrower
        xs = np.clip(np.rint(side_m + cx + (cols - cx) * s).astype(int), 0, Wc - 1)
        base = top_m + r * ct
        for d in range(thickness):  # the slab's side, darker downwards
            y = int(base + d)
            if 0 <= y < Hc:
                canvas[y, xs] = wall * (1 - 0.6 * d / thickness)
                alpha[y, xs] = 1
        nxt = lift[min(r + 1, h - 1), cols]
        drop = np.maximum(lift[r, cols] - nxt, 0) + ct
        ytop = base - lift[r, cols]
        for k in range(int(np.ceil(drop.max())) + 1):  # fill down to where the next row starts
            sel = k <= drop
            yy = np.clip(np.rint(ytop[sel] + k).astype(int), 0, Hc - 1)
            canvas[yy, xs[sel]] = col[r, cols[sel]]
            alpha[yy, xs[sel]] = 1
    return canvas, alpha


def background(hh, ww, c_top, c_bottom, warm_spot):
    y, x = np.mgrid[0:hh, 0:ww].astype(np.float32)
    g = np.clip((0.6 * y / hh + 0.4 * x / ww), 0, 1)[..., None]
    bg = np.array(c_top) * (1 - g) + np.array(c_bottom) * g
    spot = np.exp(-(((x / ww - warm_spot[0]) ** 2 + (y / hh - warm_spot[1]) ** 2) / (2 * 0.25**2)))[..., None]
    bg = bg + 0.10 * spot * np.array([1.0, 0.75, 0.45])
    vign = 1 - 0.55 * np.clip(np.hypot(x / ww - 0.5, y / hh - 0.5) / 0.75, 0, 1) ** 2
    return bg * vign[..., None]


def compose(canvas, alpha, bg, shadow_offset, grain=0.018, seed=1):
    dy, dx = shadow_offset
    sh = ndi.gaussian_filter(ndi.shift(alpha, (dy, dx), order=0), 18)
    out = bg * (1 - 0.65 * sh)[..., None]
    out = out * (1 - alpha[..., None]) + canvas * alpha[..., None]
    rng = np.random.default_rng(seed)
    out = out + rng.normal(0, grain, out.shape[:2])[..., None]
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def spaced(text, n=1):
    return (" " * n).join(text)


def title(img, lines):
    d = ImageDraw.Draw(img)
    W_, H_ = img.size
    y = int(H_ * 0.06)
    for text, size_frac, font_file, gap in lines:
        f = ImageFont.truetype(font_file, int(W_ * size_frac))
        tw = d.textlength(text, font=f)
        d.text(((W_ - tw) / 2, y), text, font=f, fill=(232, 222, 205))
        y += int(W_ * size_frac * gap)
    return img


def save(arr, name, width=2400):
    img = Image.fromarray(arr)
    img = img.resize((width, int(img.height * width / img.width)), Image.LANCZOS)
    img.save(OUT / name, quality=88)
    log(f"saved {name} {img.size}")
    return img


DIDOT = "/System/Library/Fonts/Supplemental/Didot.ttc"
TITLE = [
    (spaced("ITINER-E 2025", 1), 0.009, DIDOT, 2.6),
    (spaced("VIAE ROMANAE", 1), 0.026, DIDOT, 1.9),
    (spaced("300,000 KM OF ROMAN ROADS", 1), 0.0085, DIDOT, 1.0),
]


def main():
    shade_nw = shading(315, 20)
    log("shading")
    light = spotlight(h, w, 0.30, 0.25, 0.45)
    earth_cream = surface(EARTH, shade_nw, (0.96, 0.93, 0.86), 0.35, light)
    bg_args = ((0.20, 0.15, 0.09), (0.09, 0.13, 0.15), (0.32, 0.22))

    # 1. flat slab, no tilt
    cv, al = project(earth_cream, 0, 0.0, 0.0, 0, (0.2, 0.13, 0.1))
    save(compose(cv, al, background(*al.shape, *bg_args), (14, 8)), "v1_flat.jpg")

    # 2. tilted slab, no text; 3. same with a title
    cv, al = project(earth_cream, 38, 0.10, 0.006, 22, (0.24, 0.14, 0.10))
    img = compose(cv, al, background(*al.shape, *bg_args), (30, 12))
    save(img, "v2_tilt.jpg")
    save(np.asarray(title(Image.fromarray(img), TITLE)), "v3_tilt_title.jpg")

    # 4. cooler slate land, golden glowing roads
    shade_w = shading(290, 25)
    gold = surface(SLATE, shade_w, (1.0, 0.80, 0.40), 0.9, spotlight(h, w, 0.35, 0.3, 0.5, 0.6, 0.55))
    cv, al = project(gold, 38, 0.10, 0.006, 22, (0.13, 0.15, 0.16))
    save(compose(cv, al, background(*al.shape, (0.07, 0.09, 0.11), (0.03, 0.04, 0.05), (0.3, 0.2)), (30, 12)), "v4_tilt_gold.jpg")

    # 5. steeper view, low sun from the west, stronger relief, title
    shade_low = shading(270, 12)
    steep = surface(EARTH, shade_low, (0.96, 0.93, 0.86), 0.45, spotlight(h, w, 0.2, 0.35, 0.5))
    cv, al = project(steep, 52, 0.16, 0.010, 30, (0.24, 0.14, 0.10))
    img = compose(cv, al, background(*al.shape, *bg_args), (40, 14))
    save(np.asarray(title(Image.fromarray(img), TITLE)), "v5_steep_title.jpg")
    log("done")



if __name__ == "__main__":
    main()
