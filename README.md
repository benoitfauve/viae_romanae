# Viae Romanae

The Roman road network as a lit relief map, rendered in Python.

![Viae Romanae: the roads of the Itiner-e database on a tilted relief slab, with context and credits](out/poster.jpg)

A follow-up to [roman_roads](https://github.com/benoitfauve/roman_roads), where I learnt the data with notebooks and built a web map ([Viae](https://benoitfauve.github.io/roman_roads/)). This repository makes one picture, the poster above (`out/poster.jpg`, 3000 px), and two squares of 1080 px with the map and the title: [`out/square.jpg`](out/square.jpg) in the same colours and [`out/square_alt.jpg`](out/square_alt.jpg) in dusk tones.

## How it is made

- **Roads:** the latest export of the [Itiner-e](https://itiner-e.org) database, roads only: 15,187 segments, 298,938 km on 2026-11-14. Rasterised so that a pixel counts the roads crossing it.
- **Land:** land within 45 km of a road, cut out as a slab.
- **Relief:** Terrarium elevation tiles; hillshade and cast shadows computed with numpy; colours by height.
- **View:** the slab is tilted, with mountains raised and the far side narrowed, drawn back to front so near terrain hides far terrain; side walls and a drop shadow.
- **Poster:** title, the context computed from the same export, and credits.
- **Colours:** on the poster and `square.jpg`, roads glow from rose in the north-west to cyan in the south-east, on dark violet land; `square_alt.jpg` has cream roads on brown and grey-green land, in dusk light.

## Run it

The environment is managed with [uv](https://docs.astral.sh/uv/). The scripts use fonts that ship with macOS (Didot, Avenir Next, Baskerville).

```bash
uv sync
uv run python poster.py out   # poster.jpg, square.jpg and square_alt.jpg, about 45 s
uv run python render.py out/render   # five early versions of the slab
```

The first run downloads the Itiner-e export (58 MB, saved as `data/itinere-YYYYMMDD.ndjson`) and 99 elevation tiles. Delete the `.ndjson` to fetch a newer export.

## HDR poster

<table>
<tr><th width="50%">Normal (<code>poster.jpg</code>)</th><th width="50%">HDR (<code>poster_hdr.avif</code>)</th></tr>
<tr>
<td width="50%" valign="top"><img src="out/poster.jpg" width="100%" alt="The normal poster"></td>
<td width="50%" valign="top"><img src="out/poster_hdr.avif" width="100%" alt="The HDR poster: on an HDR screen the roads glow brighter than white"></td>
</tr>
</table>

On a screen without HDR the two look the same. [Open the HDR poster on its own](https://raw.githubusercontent.com/benoitfauve/viae_romanae/main/out/poster_hdr.avif) to see it full size (GitHub's file page does not preview AVIF).

[`out/poster_hdr.avif`](out/poster_hdr.avif): the same poster, with the roads glowing brighter than white on an HDR display (Chrome, Safari, Photos or Preview on a Mac with an XDR or HDR screen). It is a gain-map AVIF: its base image is the normal poster, so other screens show exactly that. Only the roads and their halo get brighter, up to 4 x SDR white (about 800 nits at the busiest junctions); land, background and text are unchanged.

```bash
uv run python poster_hdr.py out      # needs avifgainmaputil (libavif); BOOST as a second argument, default 4
```

## Vintage atlas

The same roads in the style of a mid-century printed atlas: stepped colours by height, dotted slopes, red main roads, brown secondary ones, dashed hypothetical ones, and Latin names ([`out/vintage_atlas.jpg`](out/vintage_atlas.jpg), 3000 px).

![Viae Romanae as a vintage atlas](out/vintage_atlas.jpg)

## Scrapbook

Everything tried on the way: seven colour themes in three views, then paper, banner and a vintage atlas.

![Scrapbook of the styles tried](scrapbook/scrapbook.jpg)

The scripts are in [`scrapbook/`](scrapbook/). To remake the sheet:

```bash
uv run python scrapbook/brainstorm_paper_banner.py out/brainstorm
uv run python scrapbook/vintage.py out   # also writes out/vintage_atlas.jpg, kept in git
uv run python scrapbook/contact.py out   # writes out/scrapbook.jpg, about 3 min
```

## Credits

Made in Python, mostly built by AI (Claude Code, a coding agent), with some human supervision. The roads are the work of the Itiner-e team and its contributors; the idea comes from Terence Teo's 2023 map.

- Roads: [Itiner-e](https://itiner-e.org), Brughmans, de Soto, Pažout and Bjerregaard Vahlstrup; dataset paper de Soto et al. (2025), Scientific Data, [doi:10.1038/s41597-025-06140-z](https://doi.org/10.1038/s41597-025-06140-z). CC BY 4.0.
- Elevation: Terrarium tiles, [AWS open data terrain tiles](https://registry.opendata.aws/terrain-tiles/) (Mapzen; SRTM, GMTED2010, ETOPO1).
- Places on the vintage atlas: [Pleiades](https://pleiades.stoa.org), CC BY 3.0.
- Inspiration: the relief map of Roman roads by Terence Teo (@researchremora), made with rayshader, first posted on 7 October 2023 on [X](https://x.com/researchremora/status/1710725613202378943) and [Instagram](https://www.instagram.com/p/CyG50JtxleN/), later shared by [Brilliant Maps](https://brilliantmaps.com/roads-of-the-roman-empire/). This project does not reuse its image, title or design files.

Independent personal project.
