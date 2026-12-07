"""Download MDT posted speed limits (ALTIS route events) to data/mdt_speed_limits.gpkg (EPSG:6514).

One row per route stretch: ROUTE_ID, FROM_MEASURE/TO_MEASURE (route miles), and the day,
night, truck and school limits in mph. This is MDT's working inventory; the State Library
speed layer used in Project 1 is far less complete.
"""
from datetime import date
from pathlib import Path

from fetch_mdt_traffic import fetch

BASE = "https://gis.mtmdt.us/server/rest/services/ALTIS/ALTIS_Route_Events/MapServer"
OUT = Path(__file__).parent / "data" / "mdt_speed_limits.gpkg"

if __name__ == "__main__":
    g = fetch(10, BASE)
    g["retrieved"] = date.today().isoformat()
    OUT.unlink(missing_ok=True)
    g.to_file(OUT, layer="speed_limits", driver="GPKG")
    print(f"{len(g):,} speed limit stretches, {(g.TO_MEASURE - g.FROM_MEASURE).sum():,.0f} route miles")
    print(g.SPEED_LIMIT.value_counts().sort_index().to_string())
