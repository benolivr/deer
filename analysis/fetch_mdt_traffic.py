"""Download MDT traffic layers to data/mdt_traffic.gpkg (EPSG:6514)."""
from datetime import date
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

BASE = "https://gis.mtmdt.us/server/rest/services/MDTGIS/Traffic/MapServer"
OUT = Path(__file__).parent / "data" / "mdt_traffic.gpkg"
LAYERS = {1: "county_dvmt", 2: "count_sites", 3: "continuous_stations", 5: "segments"}
PAGE = 1000


def get(url, **params):
    r = requests.get(url, params=params, timeout=90)
    r.raise_for_status()
    j = r.json()
    if "error" in j:  # ArcGIS reports errors with HTTP 200
        raise RuntimeError(f"{url}: {j['error']}")
    return j


def fetch(layer_id, base=BASE):
    url = f"{base}/{layer_id}/query"
    n = get(url, where="1=1", returnCountOnly="true", f="json")["count"]
    pages = []
    for offset in range(0, n, PAGE):
        fc = get(url, where="1=1", outFields="*", outSR=6514, orderByFields="OBJECTID",
                 resultOffset=offset, resultRecordCount=PAGE, f="geojson")
        pages.append(gpd.GeoDataFrame.from_features(fc["features"], crs=6514))
    g = pd.concat(pages, ignore_index=True)
    if len(g) != n or g.OBJECTID.nunique() != n:
        raise RuntimeError(f"layer {layer_id}: got {len(g)} of {n} rows")
    return g.rename(columns={"OBJECTID": "source_objectid"})


if __name__ == "__main__":
    layers = {name: fetch(i) for i, name in LAYERS.items()}  # fetch all before replacing
    OUT.unlink(missing_ok=True)
    for name, g in layers.items():
        g["retrieved"] = date.today().isoformat()
        g.to_file(OUT, layer=name, driver="GPKG")
        print(f"{name}: {len(g):,} rows, {int(g.geometry.isna().sum())} without geometry")
