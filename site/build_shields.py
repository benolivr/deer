"""Pack the route shield SVGs (shields_svg/, public domain, from Wikimedia Commons) into a MapLibre sprite sheet.

Writes shields.png + .json and shields@2x.png + .json; icon names are the file stems (I-90, US-93, MT-200, S-201).
Run: uv run --with pillow python site/build_shields.py
"""
import io
import json
import pathlib
import subprocess

from PIL import Image

HERE = pathlib.Path(__file__).parent
from deer import SITE

SRC, OUT = HERE / "shields_svg", SITE
HEIGHT = 22      # shield height in CSS px on the map
SHEET_W = 1024   # sheet width at 1x


def raster(svg, h):
    png = subprocess.run(["rsvg-convert", "-h", str(h), str(svg)], capture_output=True, check=True).stdout
    return Image.open(io.BytesIO(png)).convert("RGBA")


for ratio, suffix in [(1, ""), (2, "@2x")]:
    icons = {f.stem: raster(f, HEIGHT * ratio) for f in sorted(SRC.glob("*.svg"))}
    # shelf packing: every icon is the same height, so fill rows left to right
    w, h, x, y, places = SHEET_W * ratio, HEIGHT * ratio + 2 * ratio, 0, 0, {}
    for name, im in icons.items():
        if x + im.width > w: x, y = 0, y + h
        places[name] = (x, y); x += im.width + 2 * ratio
    sheet = Image.new("RGBA", (w, y + h))
    index = {}
    for name, im in icons.items():
        px, py = places[name]
        sheet.paste(im, (px, py))
        index[name] = {"x": px, "y": py, "width": im.width, "height": im.height, "pixelRatio": ratio}
    sheet.save(OUT / f"shields{suffix}.png", optimize=True)
    (OUT / f"shields{suffix}.json").write_text(json.dumps(index, separators=(",", ":")))
    print(f"shields{suffix}.png", sheet.size, f"{(OUT / f'shields{suffix}.png').stat().st_size // 1024} KB", len(index), "icons")
