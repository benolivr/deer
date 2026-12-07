"""News map layer: U-and-up roads, 1-MVMT empirical Bayes, percentile tiers.

hazard_tier = percentiles (50/75/90/99) of this layer's own rates; hazard_tier_fixed = the
main map's fixed rate breaks, used only to decide print_safe.

Adds layer `news_map` to data/rate_lixels.gpkg (run build_rate_lixels.py and robustness.py
first) and data/news_hotspots.csv. `print_safe` marks Critical lixels that are Critical in
every check, so they can be named in print.
"""
import geopandas as gpd
import numpy as np
import pandas as pd

import build_rate_lixels as B
from fetch_mdt_traffic import get
from street_type_sensitivity import network

EB = 1.0   # prior exposure, MVMT
ROUTES = "https://gis.mtmdt.us/server/rest/services/MDTGIS/Routes/MapServer"
CACHE = B.DATA / "mdt_route_attributes.csv"
GAP_MI = 0.5  # merge Critical lixels into one stretch across gaps up to this long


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


def stretches(lix, flag, gap=GAP_MI):
    """Label runs of flagged lixels along each route (gaps <= `gap` miles are bridged)."""
    lab = np.full(len(lix), -1)
    n = 0
    f = lix[flag].sort_values(["corridor", "mile"])
    prev = None
    for i, c, m in zip(f.index, f.corridor, f.mile):
        if prev is None or prev[0] != c or m - prev[1] > gap:
            n += 1
        lab[i] = n
        prev = (c, m)
    return lab


if __name__ == "__main__":
    main = gpd.read_file(B.DATA / "rate_lixels.gpkg", layer="lixels_master", ignore_geometry=True)
    _, breaks = B.tier(main.rate.to_numpy(), main.hazard_tier.ne("0. Insufficient Traffic").to_numpy())
    mean = main.deer.sum() / main.mvmt.sum()

    lix, mid = network((*B.SYSTEMS, "U"))
    rural = lix.system.ne("U").to_numpy()
    tri = lix.tri.to_numpy()
    lo, hi = np.log(np.percentile(main.tri, [5, 95]))  # same terrain anchors as the main map
    sg = B.SIGMA * (1 + B.TERRAIN_STRENGTH * (1 - 2 * np.clip((np.log(tri) - lo) / (hi - lo), 0, 1)))

    def version(deer, mvmt, sigma=sg, b=EB):
        k = B.smooth(mid, np.c_[deer, mvmt], sigma)
        r = np.where(k[:, 0] > 0, (k[:, 0] + b * mean) / (k[:, 1] + b), 0)
        return r, k

    rate, k = version(lix.deer, lix.mvmt)
    drawn = k[:, 1] >= B.MIN_MVMT
    t = B.tier(rate, drawn, breaks)[0].astype(str)
    crit = np.char.startswith(t, "5")

    pts = B.load_deer_points(lix.crs)
    idx = B.assign(pts, mid, lix.corridor)
    ok = idx >= 0
    count = lambda keep: np.bincount(idx[ok & keep], pts.Quantity[ok & keep], minlength=len(lix)).astype(float)
    n17 = (pts.date.dt.year != 2017).to_numpy()
    dup = pts.drop(columns=["geometry", "source_row"]).duplicated().to_numpy()
    checks = {"no_2017": version(count(n17), lix.mvmt_no2017)[0],
              "no_duplicates": version(count(~dup), lix.mvmt)[0],
              "eb2": version(lix.deer, lix.mvmt, b=2.0)[0],
              "no_terrain": version(lix.deer, lix.mvmt, np.full(len(lix), B.SIGMA))[0]}
    flags = {n: (r > breaks[3]) & drawn for n, r in checks.items()}
    lix["n_checks_critical"] = sum(f.astype(int) for f in flags.values())
    ver = gpd.read_file(B.DATA / "rate_lixels.gpkg", layer="hazard_tiers_versions", ignore_geometry=True)
    assert (ver.corridor.to_numpy() == lix.corridor[rural].to_numpy()).all()
    all5 = np.zeros(len(lix), bool)
    all5[rural] = (ver.n_critical == ver.n_versions).to_numpy()
    lix["print_safe"] = crit & all5 & np.logical_and.reduce(list(flags.values()))

    lix["rate"] = rate
    lix["deer_k"], lix["mvmt_k"] = k.T
    lix["hazard_tier_fixed"] = t
    # percentiles of this layer's own rates, among rated roads with carcasses nearby
    pt, pct_breaks = B.tier(rate, drawn)
    lix["hazard_tier"] = pt.astype(str)
    plab = {"0. Insufficient Traffic": "0. Too little traffic to rate",
            "0. No Collisions": "0. No recorded carcasses nearby",
            "1. Low": "1. Bottom 50%", "2. Moderate": "2. 50th to 75th percentile",
            "3. High": "3. 75th to 90th percentile", "4. Very High": "4. 90th to 99th percentile",
            "5. Critical Hotspot": "5. Top 1%"}
    lix["pct_tier"] = [plab[x] for x in pt.astype(str)]
    assert (lix.pct_tier[lix.print_safe] == "5. Top 1%").all()
    for c, v in attach(lix, route_attributes()).items():
        lix[c.lower()] = v
    lix.insert(0, "lixel_id", range(len(lix)))

    # self-checks: shrinking cannot raise a rate above the mean, and every road has a class
    raw = np.divide(k[:, 0], k[:, 1], out=np.zeros(len(k)), where=k[:, 1] > 0)
    assert (rate[raw > mean] <= raw[raw > mean] + 1e-9).all()
    assert lix.hazard_tier.notna().all() and lix.pct_tier.notna().all()

    out = lix.drop(columns="mi")
    out.to_file(B.DATA / "rate_lixels.gpkg", layer="news_map", driver="GPKG")

    lix["stretch"] = stretches(lix, lix.print_safe.to_numpy())
    s = lix[lix.stretch > 0]
    tbl = s.groupby("stretch").apply(lambda g: pd.Series({
        "route": g.corridor.iat[0], "signed": "/".join(sorted(set(g.sign_route.dropna()))), "county": "/".join(sorted(set(g.county.dropna()))),
        "mile_from": g.mile.min(), "mile_to": g.mile.max(), "miles": g.mi.sum(),
        "deer_2016_2025": int(g.deer.sum()), "mvmt": g.mvmt.sum(), "raw_rate": g.deer.sum() / g.mvmt.sum(),
        "aadt_2025": int(g.aadt.median()), "maintained_by_state": "/".join(sorted(set(g.state_mnt.dropna())))})
    ).sort_values("miles", ascending=False)
    tbl.to_csv(B.DATA / "news_hotspots.csv", index=False)

    mi = lix.mi.to_numpy()
    print("percentile breaks", pct_breaks.round(3))
    print("breaks", breaks.round(3), "mean", round(mean, 4))
    print(lix.groupby("hazard_tier_fixed").mi.sum().round(1).to_string())
    print("by U:", lix.groupby(["system", "hazard_tier_fixed"]).mi.sum().unstack(fill_value=0).round(0).to_string())
    print("Critical mi", mi[crit].sum(), "print_safe mi", mi[lix.print_safe].sum())
    for n, f in flags.items():
        print(n, "of Critical still Critical:", round(mi[crit & f].sum() / mi[crit].sum(), 3))
    c0 = lix[crit & ~rural]
    print("U critical", c0.mi.sum())
    print("not named:", lix[crit & ~lix.print_safe].groupby(["corridor", "sign_route"], dropna=False).mi.sum().round(1).sort_values().tail(12).to_dict())
    print("unsigned-null sign_route share, U excluded", lix[rural].sign_route.isna().mean(), "state_mnt", lix[rural].state_mnt.value_counts(dropna=False).to_dict())
    print(tbl.round(2).to_string())
