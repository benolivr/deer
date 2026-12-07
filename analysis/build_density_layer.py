"""Non-normalized twin of `news_map`: carcass kernel density, no division by traffic.

Same lixels (roads with MDT traffic data), same kernel, same percentile tiers and tier names,
so the news_map QGIS style applies unchanged. Writes data/density_lixels.gpkg, layer
`news_map_density`. Run build_news_layer.py first.
"""
import geopandas as gpd
import numpy as np

import build_rate_lixels as B

if __name__ == "__main__":
    lix = gpd.read_file(B.DATA / "rate_lixels.gpkg", layer="news_map")
    drawn = (lix.hazard_tier != "0. Insufficient Traffic").to_numpy()  # same mask as the rate map
    lix["density"] = lix.deer_k  # kernel-weighted carcasses, 2016-2025
    t, breaks = B.tier(lix.density.to_numpy(), drawn)
    lix["hazard_tier"] = t.astype(str)
    lix = lix[["lixel_id", "corridor", "mile", "system", "sign_route", "route_name", "county",
               "aadt", "deer", "density", "rate", "hazard_tier", "geometry"]]
    assert (lix.hazard_tier == "0. Insufficient Traffic").sum() == (~drawn).sum()
    lix.to_file(B.DATA / "density_lixels.gpkg", layer="news_map_density", driver="GPKG")
    print("density breaks p50/75/90/99:", breaks.round(2))
    print(lix.hazard_tier.value_counts().sort_index().to_string())
