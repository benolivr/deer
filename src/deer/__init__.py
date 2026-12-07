"""Shared code for benoliver.dev/deer. Every path in the project comes from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"          # raw and derived data, not committed (see data/README.md)
RESULTS = DATA / "audit"      # small outputs of the analysis/ stages, read by site/
SITE = ROOT / "docs"          # the website GitHub Pages serves
