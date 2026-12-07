"""MDT route attributes (signed route, county, maintenance section) and their lookup by route and mile."""
import numpy as np
import pandas as pd

from deer import DATA
from deer.arcgis import get

ROUTES = "https://gis.mtmdt.us/server/rest/services/MDTGIS/Routes/MapServer"
CACHE = DATA / "mdt_route_attributes.csv"


def route_attributes():
    if CACHE.exists():
        return pd.read_csv(CACHE, dtype={"MAINT_SECT": str})
    want = "ROUTE_ID,BEGIN_MILE,END_MILE,SIGN_ROUTE,ROUTE_NAME,COUNTY,CITY,STATE_MNT,MAINT_SECT"
    rows = []
    for layer in (0, 1):  # on-system, off-system
        url = f"{ROUTES}/{layer}/query"
        # only routes outside local/ramp systems matter; filter after download
        n = get(url, where="1=1", returnCountOnly="true", f="json")["count"]
        for off in range(0, n, 1000):
            j = get(url, where="1=1", outFields=want, returnGeometry="false", f="json",
                    orderByFields="OBJECTID", resultOffset=off, resultRecordCount=1000)
            rows += [x["attributes"] for x in j["features"]]
    r = pd.DataFrame(rows)
    r.to_csv(CACHE, index=False)
    return r


def attach(lix, attr):
    """Interval lookup of signed route etc. by route and mile."""
    attr = attr[attr.ROUTE_ID.isin(lix.corridor)]
    cols = ["SIGN_ROUTE", "ROUTE_NAME", "COUNTY", "CITY", "STATE_MNT", "MAINT_SECT"]
    out = {c: np.full(len(lix), None, object) for c in cols}
    groups = {k: g.sort_values("BEGIN_MILE") for k, g in attr.groupby("ROUTE_ID")}
    for route, rows in lix.groupby("corridor").indices.items():
        if route not in groups:
            continue
        g = groups[route]
        j = np.searchsorted(g.BEGIN_MILE.to_numpy(), lix.mile.to_numpy()[rows], side="right") - 1
        j = np.clip(j, 0, None)
        inside = lix.mile.to_numpy()[rows] <= g.END_MILE.to_numpy()[j] + 0.1
        for c in cols:
            out[c][rows] = np.where(inside, g[c].to_numpy(object)[j], None)
    return out
