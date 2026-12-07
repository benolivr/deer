"""Screenshot the live statewide map for the page header, in both themes (hero*.webp).

Run with the site served locally (the deer-web preview, or `npx http-server .. -p 8137`):
    uv run --with playwright python capture_hero.py
Uses the installed Google Chrome, so no browser download is needed. Writes hero(-dark)-4800.webp (3x) and hero(-dark).webp (half size), light and dark. Rerun after changing map colors or style.
"""
import io
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8137/#capture"
WEB = Path(__file__).parents[1]  # the site is the repo root

# one sharp capture per theme (4800 px wide, for 4K and other high-density screens) and a smaller copy of each;
# the page picks the theme's pair with CSS and the size with srcset
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    for scheme, stem in [("light", "hero"), ("dark", "hero-dark")]:
        # the page follows the device's light/dark setting when the reader hasn't picked one
        page = b.new_page(viewport={"width": 1600, "height": 760}, device_scale_factor=3, color_scheme=scheme)
        page.goto(URL)
        # ready = the style loaded; then wait until every tile is drawn
        page.wait_for_function("typeof map !== 'undefined' && ready && map.getLayer('d-str') && map.loaded() && map.areTilesLoaded()", timeout=60000)
        page.evaluate("new Promise(r => map.once('idle', r) && map.triggerRepaint())")
        big = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
        page.close()
        small = big.resize((big.width // 2, big.height // 2), Image.LANCZOS)
        for img, name in [(big, f"{stem}-4800.webp"), (small, f"{stem}.webp")]:
            img.save(WEB / name, "WEBP", quality=80, method=6)
            print(name, img.size, (WEB / name).stat().st_size // 1024, "KB")
    b.close()
