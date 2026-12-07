"""Download Montana Highway Patrol traffic stops, 2009-2017 (Stanford Open Policing Project).

Pierson et al. 2020, Nature Human Behaviour. Cleaned stop records with latitude/longitude,
violation and outcome. Saved unopened to data/mhp_stops/; read with pandas straight from the zip.
"""
from pathlib import Path

import requests

URL = "https://stacks.stanford.edu/file/druid:wb225bk3255/wb225bk3255_mt_statewide_2023_01_26.csv.zip"
OUT = Path(__file__).parent / "data" / "mhp_stops" / "mt_statewide_2023_01_26.csv.zip"

if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    with requests.get(URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = OUT.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(OUT)
    print(f"{OUT.stat().st_size / 1e6:.1f} MB -> {OUT}")
