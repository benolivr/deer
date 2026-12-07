"""Paged reads from MDT and FWP ArcGIS REST services."""
import geopandas as gpd
import pandas as pd
import requests

PAGE = 1000


def get(url, **params):
    r = requests.get(url, params=params, timeout=90)
    r.raise_for_status()
    j = r.json()
    if "error" in j:  # ArcGIS reports errors with HTTP 200
        raise RuntimeError(f"{url}: {j['error']}")
    return j


def fetch(layer_id, base):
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
