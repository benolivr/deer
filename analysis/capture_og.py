"""Screenshot web/og.html to web/og.png, the 1200x630 link preview card.

Run with the site served locally (the deer-web preview, or `npx http-server web -p 8137`):
    uv run --with playwright python capture_og.py [base URL]
Rerun after changing the design or the header map (it uses hero-4800.webp).
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8137"
OUT = Path(__file__).parent / "web" / "og.png"

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome")
    page = b.new_page(viewport={"width": 1200, "height": 630})
    page.goto(f"{BASE}/og.html")
    page.evaluate("document.fonts.ready")
    page.wait_for_function("[...document.images].every(i => i.complete && i.naturalWidth)")
    page.screenshot(path=str(OUT))
    b.close()
print(OUT.name, OUT.stat().st_size // 1024, "KB")
