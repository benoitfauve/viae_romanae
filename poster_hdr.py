"""HDR version of the poster: the roads glow brighter than white on an HDR display.

Usage: python poster_hdr.py OUT_DIR [BOOST]
Writes poster_hdr.avif, a gain-map AVIF. Its base image is the normal poster (the same
picture as poster.jpg), so any screen without HDR shows exactly that. On an HDR display
(Chrome, Safari, the macOS Photos and Preview apps) the roads and their halo light up to
BOOST times SDR white (default 4); land, background and text stay as they are.

The road light is the poster's own glow map, sent through the same tilt and resize as
the poster, so the brighter light sits on the drawn roads pixel for pixel.
Needs avifgainmaputil (libavif). About a minute.
"""

import struct
import subprocess
import sys
import zlib

import numpy as np
from PIL import Image

import poster as p
import render as r

BOOST = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0  # peak road light, x SDR white
SDR_WHITE_NITS = 203.0  # reference white (ITU-R BT.2408)
M709_TO_2020 = np.array([  # linear BT.709 to linear BT.2020 (ITU-R BT.2087)
    [0.6274, 0.3293, 0.0433],
    [0.0691, 0.9195, 0.0114],
    [0.0164, 0.0880, 0.8956],
])


def srgb_decode(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def pq_encode(nits):
    m1, m2 = 2610 / 16384, 2523 / 4096 * 128
    c1, c2, c3 = 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32
    l = np.clip(nits / 10000.0, 0.0, 1.0) ** m1
    return ((c1 + c2 * l) / (1 + c3 * l)) ** m2


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def write_png16_pq(path, signal):
    """16-bit RGB PNG with a cICP chunk: BT.2020 (9), PQ (16), RGB (0), full range (1)."""
    hh, ww, _ = signal.shape
    v = np.round(np.clip(signal, 0, 1) * 65535).astype(">u2")
    raw = b"".join(b"\x00" + row.tobytes() for row in v.reshape(hh, ww * 3))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", ww, hh, 16, 2, 0, 0, 0))
    png += chunk(b"cICP", bytes([9, 16, 0, 1])) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def road_light(alpha_shape, size):
    """The glow map on the poster's pixels: tilted like the slab, padded and resized like poster()."""
    g = p.electric_glow().astype(np.float32)
    canvas, alpha = r.project(np.repeat(g[..., None], 3, axis=2), wall_rgb=(0, 0, 0), **p.TILT)
    assert alpha.shape == alpha_shape, "the light must be projected exactly like the slab"
    m = canvas[..., 0] * alpha
    m = np.pad(m, ((0, int(0.45 * m.shape[0])), (0, 0)))  # the text band, as in poster()
    k = size[0] / m.shape[1]
    m = p.resize_float(m, (size[0], int(m.shape[0] * k)))
    return np.clip(m[: size[1]], 0, 1)


def main():
    t = p.THEMES["electric"]
    canvas, alpha = p.slab(t)
    sdr = p.poster(t, canvas, alpha)  # the normal poster, as in poster.jpg
    base = r.OUT / "poster_sdr.png"
    sdr.save(base)
    r.log(f"base {sdr.size}")

    m = road_light(alpha.shape, sdr.size)
    lin = srgb_decode(np.asarray(sdr, dtype=np.float32) / 255.0)
    hdr = lin * (1 + (BOOST - 1) * m)[..., None]  # 1 = SDR white
    nits = hdr @ M709_TO_2020.T * SDR_WHITE_NITS
    alt = r.OUT / "poster_hdr_pq.png"
    write_png16_pq(alt, pq_encode(nits))
    r.log(f"HDR alternate, road light up to {BOOST} x, peak {nits.max():.0f} nits")

    out = r.OUT / "poster_hdr.avif"
    subprocess.run(
        ["avifgainmaputil", "combine", str(base), str(alt), str(out), "--cicp-alternate", "9/16/9", "-q", "90"],
        check=True, stdout=subprocess.DEVNULL,
    )
    r.log(f"saved {out.name} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
