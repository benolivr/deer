"""Download MDT traffic layers to data/mdt_traffic.gpkg (EPSG:6514)."""
from datetime import date

from deer import DATA
from deer.arcgis import fetch

BASE = "https://gis.mtmdt.us/server/rest/services/MDTGIS/Traffic/MapServer"
OUT = DATA / "mdt_traffic.gpkg"
LAYERS = {1: "county_dvmt", 2: "count_sites", 3: "continuous_stations", 5: "segments"}



if __name__ == "__main__":
    layers = {name: fetch(i, BASE) for i, name in LAYERS.items()}  # fetch all before replacing
    OUT.unlink(missing_ok=True)
    for name, g in layers.items():
        g["retrieved"] = date.today().isoformat()
        g.to_file(OUT, layer=name, driver="GPKG")
        print(f"{name}: {len(g):,} rows, {int(g.geometry.isna().sum())} without geometry")
