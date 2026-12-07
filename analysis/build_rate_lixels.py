"""Whole-year deer carcasses per MVMT on 160 m lixels -> data/rate_lixels.gpkg.

rate = KDE(deer) / KDE(MVMT), same Gaussian kernel for both (2D Euclidean, as in Project 1).
Kernel width varies with terrain ruggedness (TRI) at each lixel midpoint: narrower where
rugged. rate_flat / hazard_tier_flat use the fixed-width kernel for comparison.
hazard_tier uses the Project 1 QGIS category values so the existing style applies.
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree
from shapely.ops import substring

from carcass_seasons import load_deer

DATA = Path(__file__).parent / "data"
LIXEL = 160.0
RADIUS = 5000.0
SIGMA = RADIUS / 2
MAX_SNAP = 500.0
TERRAIN_STRENGTH = 0.15  # kernel width varies +/- this share; 0 = fixed width
MIN_MVMT = 1.0          # least kernel-weighted MVMT for a drawable rate
# MDT systems whose carcasses are collected by MDT: Interstate, NHS, Primary, Secondary,
# state highway. Local (L), ramps (R) and city streets (U) have traffic but ~no pickups.
SYSTEMS = ("I", "N", "P", "S", "X")


def make_lixels(seg):
    rows = []
    for r in seg.itertuples():
        n = max(1, int(np.ceil(r.geometry.length / LIXEL)))
        edges = np.linspace(0, r.geometry.length, n + 1)
        miles = np.linspace(r.CORR_MIOFF, r.CORR_ENDMI, n + 1)
        for a, b, mile in zip(edges[:-1], edges[1:], (miles[:-1] + miles[1:]) / 2):
            rows.append((r.CORRIDOR, mile, r.sys, r.SITE_ID, r.aadt, r.mvmt_year / n,
                         r.mvmt_year_no2017 / n, substring(r.geometry, a, b)))
    return gpd.GeoDataFrame(rows, columns=["corridor", "mile", "system", "site_id", "aadt", "mvmt",
                                           "mvmt_no2017", "geometry"], crs=seg.crs)


def assign(deer, mid, corridor):
    """Nearest lixel on the carcass's own route; -1 if farther than MAX_SNAP."""
    idx = np.full(len(deer), -1)
    xy = np.c_[deer.geometry.x, deer.geometry.y]
    groups = pd.Series(range(len(mid))).groupby(np.asarray(corridor)).indices
    for route, rows in deer.groupby("route").indices.items():
        if route in groups:
            d, j = cKDTree(mid[groups[route]]).query(xy[rows])
            idx[rows] = np.where(d <= MAX_SNAP, groups[route][j], -1)
    # I-90 runs on I-15 near Butte; that stretch has no AADT under I-90
    lost = np.where((idx < 0) & (deer.route == "C000090A"))[0]
    if len(lost):
        i15 = groups["C000015A"]
        d, j = cKDTree(mid[i15]).query(xy[lost])
        idx[lost] = np.where(d <= MAX_SNAP, i15[j], -1)
    return idx


def smooth(mid, values, sigma=SIGMA):
    """Kernel sums (peak weight 1) of each column of `values` at each midpoint.

    `sigma` is a scalar or one width per midpoint; the kernel is cut off at 2 sigma.
    """
    sigma = np.broadcast_to(np.asarray(sigma, float), len(mid))
    tree = cKDTree(mid)
    out = np.zeros((len(mid), values.shape[1]))
    for i in range(0, len(mid), 5000):
        sg = sigma[i:i + 5000]
        m = cKDTree(mid[i:i + 5000]).sparse_distance_matrix(
            tree, 2 * sg.max(), output_type="coo_matrix").tocsr()
        row_sigma = np.repeat(sg, np.diff(m.indptr))
        # zero distance (a lixel to itself) is stored explicitly and must get weight 1
        m.data = np.exp(-0.5 * (m.data / row_sigma) ** 2) * (m.data <= 2 * row_sigma)
        out[i:i + 5000] = m @ values
    return out


def sample_tri(lix):
    """TRI at each lixel midpoint; NaN outside Montana."""
    c = lix.geometry.interpolate(0.5, normalized=True)
    with rasterio.open(DATA / "montana_tri_1km.tif") as r:
        pts = c.to_crs(r.crs)
        v = np.array([x[0] for x in r.sample(zip(pts.x, pts.y))], float)
        v[v == r.nodata] = np.nan
    return v


def terrain_sigma(tri, strength=TERRAIN_STRENGTH):
    """Log-TRI scaled 0 (flat, network p5) to 1 (rugged, p95) -> kernel width."""
    lo, hi = np.log(np.percentile(tri, [5, 95]))
    t = np.clip((np.log(tri) - lo) / (hi - lo), 0, 1)
    return SIGMA * (1 + strength * (1 - 2 * t))


def tier(rate, drawn, breaks=None):
    pos = rate[drawn & (rate > 0)]
    p = np.percentile(pos, [50, 75, 90, 99]) if breaks is None else breaks
    names = np.array(["1. Low", "2. Moderate", "3. High", "4. Very High", "5. Critical Hotspot"])
    out = names[np.searchsorted(p, rate, side="left")].astype(object)
    out[rate <= 0] = "0. No Collisions"
    out[~drawn] = "0. Insufficient Traffic"
    return out, p


def no_tri_layer(lix):
    """Fixed-width kernel result, with the same field names so QGIS styles carry over."""
    return (lix.drop(columns=["rate", "hazard_tier", "deer_k", "mvmt_k", "tri", "sigma_m"])
            .rename(columns={"rate_flat": "rate", "hazard_tier_flat": "hazard_tier"}))


def load_network():
    e = gpd.read_file(DATA / "exposure.gpkg")
    s = gpd.read_file(DATA / "mdt_traffic.gpkg", layer="segments", ignore_geometry=True)
    s["sys"] = s.DEPT_ID.str.extract(r"^([A-Z]+)")[0]
    s["CORR_MIOFF"] = pd.to_numeric(s.CORR_MIOFF)
    return e.merge(s[["CORRIDOR", "CORR_MIOFF", "sys"]], on=["CORRIDOR", "CORR_MIOFF"],
                   validate="1:1")


def load_deer_points(crs):
    d = load_deer()
    d["route"] = d["Route Name"].astype(str).str.replace(r"D$", "A", regex=True)
    return gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.SMS_X_CORD, d.SMS_Y_CORD),
                            crs=32100).to_crs(crs)


if __name__ == "__main__":
    net = load_network()
    net = net[net.sys.isin(SYSTEMS)]
    lix = make_lixels(net)
    assert np.isclose(lix.mvmt.sum(), net.mvmt_year.sum())  # cutting conserves exposure
    lix["tri"] = sample_tri(lix)
    print(f"dropping {lix.tri.isna().sum()} lixels outside Montana")
    lix = lix[lix.tri.notna()].reset_index(drop=True)
    lix["sigma_m"] = terrain_sigma(lix.tri.to_numpy())
    c = lix.geometry.interpolate(0.5, normalized=True)
    mid = np.c_[c.x, c.y]
    deer = load_deer_points(lix.crs)
    idx = assign(deer, mid, lix.corridor)
    ok = idx >= 0
    lix["deer"] = np.bincount(idx[ok], deer.Quantity[ok], minlength=len(lix))
    vals = lix[["deer", "mvmt"]].to_numpy(float)

    # a uniform rate must come back uniform, and strength 0 must equal the fixed kernel
    u = smooth(mid, np.c_[lix.mvmt * 0.5, lix.mvmt], lix.sigma_m.to_numpy())
    assert np.allclose(u[:, 0] / u[:, 1], 0.5)
    flat = smooth(mid, vals)
    assert np.allclose(flat, smooth(mid, vals, terrain_sigma(lix.tri.to_numpy(), 0)))
    t = terrain_sigma(np.array([1.0, 5.0, 60.0]))
    assert t[0] > t[1] > t[2]  # more rugged -> narrower

    lix["deer_k"], lix["mvmt_k"] = smooth(mid, vals, lix.sigma_m.to_numpy()).T
    lix["rate"] = lix.deer_k / lix.mvmt_k
    drawn = (lix.mvmt_k >= MIN_MVMT).to_numpy()
    lix["hazard_tier"], p = tier(lix.rate.to_numpy(), drawn)
    lix["rate_flat"] = flat[:, 0] / flat[:, 1]
    lix["hazard_tier_flat"], p_flat = tier(lix.rate_flat.to_numpy(), flat[:, 1] >= MIN_MVMT)

    lix.insert(0, "lixel_id", range(len(lix)))
    tmp = DATA / "rate_lixels.tmp.gpkg"  # swap in only when complete
    tmp.unlink(missing_ok=True)
    lix.to_file(tmp, layer="lixels_master", driver="GPKG")
    no_tri_layer(lix).to_file(tmp, layer="hazard_tiers_no_tri", driver="GPKG")
    tmp.replace(DATA / "rate_lixels.gpkg")
    print(f"{len(lix):,} lixels; deer assigned {deer.Quantity[ok].sum():,} of {deer.Quantity.sum():,}")
    print("statewide rate", lix.deer.sum() / lix.mvmt.sum())
    print("breaks p50/75/90/99 (deer per MVMT):", p.round(3), "flat kernel:", p_flat.round(3))
    print(lix.hazard_tier.value_counts().sort_index().to_string())
