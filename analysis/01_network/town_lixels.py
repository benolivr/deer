"""The lixel network with town streets (system U) added, for placing 1-mile units.

Writes layer town_lixels to data/rate_lixels.gpkg (run rate_lixels.py first).
"""
import numpy as np

import deer.lixels as B
from deer import DATA


def network(systems):
    net = B.load_network()
    net = net[net.sys.isin(systems)]
    lix = B.make_lixels(net)
    lix["tri"] = B.sample_tri(lix)
    lix = lix[lix.tri.notna()].reset_index(drop=True)
    lix["mi"] = lix.length / 1609.344
    c = lix.geometry.interpolate(0.5, normalized=True)
    mid = np.c_[c.x, c.y]
    deer = B.load_deer_points(lix.crs)
    idx = B.assign(deer, mid, lix.corridor)
    ok = idx >= 0
    lix["deer"] = np.bincount(idx[ok], deer.Quantity[ok], minlength=len(lix))
    return lix, mid


lix, _ = network((*B.SYSTEMS, "U"))
lix[["corridor", "mile", "tri", "geometry"]].to_file(
    DATA / "rate_lixels.gpkg", layer="town_lixels", driver="GPKG")
print(f"{len(lix):,} lixels, {lix.mi.sum():,.0f} mi")
