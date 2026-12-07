"""Seasonal and yearly exposure (MVMT) per MDT traffic segment. Writes data/exposure.gpkg."""
import geopandas as gpd
import numpy as np
import pandas as pd

from deer import DATA
from deer.carcasses import LAG_DAYS
from deer.exposure import build

seg = gpd.read_file(DATA / "mdt_traffic.gpkg", layer="segments")
sites = gpd.read_file(DATA / "mdt_traffic.gpkg", layer="count_sites", ignore_geometry=True)
for c in ("SEC_LNT_MI", "CORR_MIOFF", "CORR_ENDMI"):
    seg[c] = pd.to_numeric(seg[c])
seg["aadt"] = pd.to_numeric(seg.TYC_AADT, errors="coerce")
bad = ~(seg.aadt > 0)
print(f"dropping {bad.sum()} segments without AADT ({seg.SEC_LNT_MI[bad].sum():.1f} mi)")
seg = seg[bad.eq(False)].reset_index(drop=True)
seg["one_way"] = seg.ONE_WAY.eq("Yes")
keep = ["CORRIDOR", "CORR_MIOFF", "CORR_ENDMI", "SEC_LNT_MI", "SITE_ID", "FACTOR_GRP",
        "CNTY_NM", "one_way", "aadt", "geometry"]
out = build(seg[keep], sites, pd.read_csv(DATA / "monthly_traffic_factors.csv"))

mv = [c for c in out if c.startswith("mvmt_")]
assert out[mv].notna().all().all() and (out[mv] > 0).all().all()
lagged = out[[f"mvmt_{s}" for s in ("winter", "spring", "summer", "fall")]].sum(axis=1)
# seasons exceed the year only by the 8 lag days (~2.2%)
assert np.allclose(lagged / out.mvmt_year, 1 + 4 * LAG_DAYS / 365.25, atol=0.01)
out.to_file(DATA / "exposure.gpkg", layer="exposure", driver="GPKG")
print(out[mv].sum().round(0).to_string())
