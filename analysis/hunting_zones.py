"""Deer carcass rates inside vs outside places where deer hunting is closed, restricted or boosted.

Zones (FWP, see fetch_fwp.py): closed to hunting, weapons restriction areas, city limits,
mapped winter range, and the Libby CWD management zone (special antlerless hunt from fall 2019).

1. Stratified rate ratio: carcasses per MVMT inside a zone vs outside, Mantel-Haenszel over
   road system x AADT quartile, so busy town roads are only compared with busy roads.
   95% interval from a cluster bootstrap over routes (stretches of one route move together).
2. Libby before/after: Poisson regression of yearly carcasses on lixels in Region 1 with
   year and lixel-group effects, offset log MVMT; the zone x after term is the change.
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.api as sm

import seasonal_swing as S

GPKG = S.DATA / "fwp_deer.gpkg"
LIBBY_START = 2020  # first full year after the fall 2019 hunt; 2021 (license jump) as a check


def flags(lix):
    """Boolean zone membership of each lixel midpoint."""
    c = gpd.GeoDataFrame(geometry=lix.geometry.interpolate(0.5, normalized=True), crs=lix.crs)

    def inside(poly):
        j = gpd.sjoin(c, poly[["geometry"]], predicate="within", how="left")
        return j.index_right.notna().groupby(level=0).any().to_numpy()

    r = gpd.read_file(GPKG, layer="restricted_areas")
    cwd = gpd.read_file(GPKG, layer="cwd_zones")
    hd = gpd.read_file(GPKG, layer="hunting_districts")
    f = pd.DataFrame({
        "closed": inside(r[r.PORTIONTYPE == "C"]),
        "weapons_restricted": inside(r[r.PORTIONTYPE == "WRA"]),
        "city_limits": inside(gpd.read_file(GPKG, layer="city_limits")),
        "libby_cwd": inside(cwd[cwd.AREANAME.str.startswith("Libby")]),
        "region1": inside(hd[hd.REG.astype(str) == "1"]),
    })
    for sp in ("mule", "whitetail"):
        d = gpd.read_file(GPKG, layer=f"{sp}_distribution")
        f[f"{sp}_winter_range"] = inside(d[d.USETYPE == "GW"])
    return f


SPEED_BANDS = [0, 45, 60, 70, 80]  # (0,45], (45,60], (60,70], (70,80] mph
SPEED_LABELS = ["45 or less", "50-60", "65-70", "75-80"]


def speed_limits(lix):
    """Posted day speed limit per lixel from MDT ALTIS, by route and milepost.

    Stretches ALTIS doesn't cover get the statutory default (MCA 61-8-303): 80 mph on
    interstates, 70 elsewhere; `filled` marks them.
    """
    z = gpd.read_file(S.DATA / "mdt_speed_limits.gpkg", ignore_geometry=True).sort_values("FROM_MEASURE")
    k = lix[["corridor", "mile"]].reset_index().sort_values("mile")
    m = pd.merge_asof(k, z[["ROUTE_ID", "FROM_MEASURE", "TO_MEASURE", "SPEED_LIMIT"]], left_on="mile",
                      right_on="FROM_MEASURE", left_by="corridor", right_by="ROUTE_ID",
                      direction="backward").set_index("index").sort_index()
    found = (m.SPEED_LIMIT.notna() & (m.mile <= m.TO_MEASURE)).to_numpy()
    default = np.where(lix.system.eq("I"), 80, 70)
    return np.where(found, m.SPEED_LIMIT, default).astype(int), ~found


def speed_band(speed):
    return pd.cut(speed, SPEED_BANDS, labels=SPEED_LABELS).astype(str)


def strata(lix, speed=None):
    """Road system x AADT quartile, and speed band when `speed` is given."""
    q = pd.qcut(lix.aadt, 4, labels=False, duplicates="drop")
    s = lix.system.astype(str) + "_" + q.astype(str)
    return s if speed is None else s + "_" + speed_band(speed)


def mh_ratio(deer, mvmt, zone, stratum):
    """Mantel-Haenszel rate ratio, zone vs rest, within strata."""
    t = pd.DataFrame({"a": deer * zone, "b": deer * ~zone, "t1": mvmt * zone, "t0": mvmt * ~zone,
                      "s": stratum}).groupby("s").sum()
    t = t[(t.t1 > 0) & (t.t0 > 0)]
    T = t.t1 + t.t0
    return (t.a * t.t0 / T).sum() / (t.b * t.t1 / T).sum()


def rate_ratios(lix, deer, mvmt, f, n_boot=500, seed=0, speed=None):
    st, routes = strata(lix, speed).to_numpy(), lix.corridor.to_numpy()
    rows_by_route = pd.Series(range(len(lix))).groupby(routes).indices
    keys = list(rows_by_route)
    rng = np.random.default_rng(seed)
    boots = [np.concatenate([rows_by_route[k] for k in rng.choice(keys, len(keys))]) for _ in range(n_boot)]
    out = []
    for z in f.columns.drop("region1"):
        zone = f[z].to_numpy()
        est = mh_ratio(deer, mvmt, zone, st)
        bs = [mh_ratio(deer[i], mvmt[i], zone[i], st[i]) for i in boots]
        out.append({"zone": z, "miles": lix.length[zone].sum() / 1609.344, "carcasses": deer[zone].sum(),
                    "crude_ratio": (deer[zone].sum() / mvmt[zone].sum()) / (deer[~zone].sum() / mvmt[~zone].sum()),
                    "mh_ratio": est, "lo": np.nanpercentile(bs, 2.5), "hi": np.nanpercentile(bs, 97.5)})
    return pd.DataFrame(out)


def band_effect(lix, deer, mvmt, band, labels, ref, speed=None, keep=None):
    """Carcass rate ratio of each `band` level vs `ref`, holding road system, AADT quartile
    (and speed band, if `speed` is given) fixed.

    Poisson on (route, band, controls) cells, offset log MVMT, errors clustered by route.
    `keep` limits the fit to some lixels (e.g. those with enough traffic to rate).
    """
    keep = np.ones(len(lix), bool) if keep is None else keep
    g = pd.DataFrame({"route": lix.corridor.to_numpy(), "band": np.asarray(band, str),
                      "system": lix.system.astype(str).to_numpy(),
                      "q": pd.qcut(lix.aadt, 4, labels=False, duplicates="drop").astype(str).to_numpy(),
                      "deer": deer, "mvmt": mvmt, "mi": lix.length.to_numpy() / 1609.344})
    controls = ["system", "q"]
    if speed is not None:
        g["sp"] = speed_band(speed).to_numpy(); controls.append("sp")
    g = g[keep]
    miles = g.groupby("band").mi.sum()
    g = g.groupby(["route", "band", *controls], as_index=False)[["deer", "mvmt"]].sum()
    g = g[g.mvmt > 0]
    X = pd.get_dummies(g[["band", *controls]], dtype=float)
    X = X.drop(columns=[f"band_{ref}"] + [next(c for c in X if c.startswith(f"{k}_")) for k in controls])
    X.insert(0, "const", 1.0)
    m = sm.GLM(g.deer, X, family=sm.families.Poisson(), offset=np.log(g.mvmt)).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(g.route)[0]})
    rows = []
    for b in labels:
        c, se = (0.0, 0.0) if b == ref else (m.params[f"band_{b}"], m.bse[f"band_{b}"])
        rows.append({"band": b, "ratio": np.exp(c), "lo": np.exp(c - 1.96 * se), "hi": np.exp(c + 1.96 * se)})
    out = pd.DataFrame(rows).set_index("band")
    out["miles"] = miles
    return out


def speed_effect(lix, deer, mvmt, speed, ref="65-70"):
    """Rate ratio by posted speed band, holding road system and AADT quartile fixed."""
    return band_effect(lix, deer, mvmt, speed_band(speed), SPEED_LABELS, ref)


STOPS = S.DATA / "mhp_stops" / "mt_statewide_2023_01_26.csv.zip"
STOP_LABELS = ["fewest", "Q2", "Q3", "most"]


def speeding_stops(lix, mid, max_snap=300.0):
    """Highway Patrol speeding stops (2009-2017) per lixel, snapped to the nearest lixel within `max_snap` m."""
    from scipy.spatial import cKDTree
    d = pd.read_csv(STOPS, usecols=["lat", "lng", "violation"], low_memory=False).dropna(subset=["lat", "lng"])
    speed = d.violation.astype(str).str.contains("111 - SPEED|109 - TRUCK SPEED").to_numpy()
    p = gpd.GeoSeries(gpd.points_from_xy(d.lng, d.lat), crs=4326).to_crs(lix.crs)
    dist, j = cKDTree(mid).query(np.c_[p.x, p.y])
    ok = (dist <= max_snap) & speed
    return np.bincount(j[ok], minlength=len(lix)).astype(float), {"stops": len(d), "speeding": int(speed.sum()),
                                                                     "snapped": int(ok.sum())}


def stop_effect(lix, deer, mvmt, stop_rate, speed, keep):
    """Rate ratio by quartile of speeding stops per MVMT, holding road system, AADT and speed band fixed."""
    q = np.full(len(lix), "none", object)
    q[keep] = pd.qcut(stop_rate[keep], 4, labels=STOP_LABELS).astype(str)
    return band_effect(lix, deer, mvmt, q, STOP_LABELS, "fewest", speed=speed, keep=keep)


def yearly_mvmt(lix):
    """Lixel MVMT per year (2017 excluded), split by its segment's AADT history."""
    e = gpd.read_file(S.DATA / "exposure.gpkg", ignore_geometry=True)
    years = [y for y in S.YEARS if y != S.DROP_YEAR]
    days = np.array([366 if y % 4 == 0 else 365 for y in years])
    w = e[[f"aadt_{y}" for y in years]].to_numpy() * days
    w = pd.DataFrame(w / w.sum(1, keepdims=True), columns=years)
    w[["CORRIDOR", "CORR_MIOFF"]] = e[["CORRIDOR", "CORR_MIOFF"]]
    k = lix[["corridor", "mile"]].reset_index().sort_values("mile")
    m = pd.merge_asof(k, w.sort_values("CORR_MIOFF"), left_on="mile", right_on="CORR_MIOFF",
                      left_by="corridor", right_by="CORRIDOR", direction="backward").set_index("index").sort_index()
    return m[years].to_numpy() * lix.mvmt_no2017.to_numpy()[:, None], years


def libby_did(SW, f, start=LIBBY_START):
    """Poisson DiD on Region 1 lixels aggregated to (zone, route, year) cells."""
    lix = SW["lix"]
    mv, years = yearly_mvmt(lix)
    keep = f.region1.to_numpy()
    cnt = SW["deer"].groupby(["lixel", "year"]).Quantity.sum().unstack(fill_value=0).reindex(
        index=range(len(lix)), columns=years, fill_value=0).to_numpy()
    df = pd.DataFrame({"zone": f.libby_cwd.to_numpy()[keep], "route": lix.corridor.to_numpy()[keep]})
    long = pd.concat([df.assign(year=y, deer=cnt[keep, i], mvmt=mv[keep, i]) for i, y in enumerate(years)])
    g = long.groupby(["zone", "route", "year"], as_index=False)[["deer", "mvmt"]].sum()
    g = g[g.mvmt > 0]
    g["zone_after"] = (g.zone & (g.year >= start)).astype(float)
    X = pd.get_dummies(g[["route", "year"]].astype(str), drop_first=True, dtype=float)
    X.insert(0, "const", 1.0); X["zone_after"] = g.zone_after
    m = sm.GLM(g.deer, X, family=sm.families.Poisson(), offset=np.log(g.mvmt)).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(g.route)[0]})
    b, se = m.params.zone_after, m.bse.zone_after
    by_year = g.groupby(["zone", "year"])[["deer", "mvmt"]].sum()
    rate = (by_year.deer / by_year.mvmt).unstack(0)
    return {"ratio": np.exp(b), "lo": np.exp(b - 1.96 * se), "hi": np.exp(b + 1.96 * se),
            "rate_by_year": rate.rename(columns={False: "rest of Region 1", True: "Libby CWD zone"}),
            "zone_carcasses": int(g.deer[g.zone].sum())}


if __name__ == "__main__":
    t = pd.Series([True, False] * 4)
    d, mv, s = np.array([2., 1, 4, 2, 6, 3, 8, 4]), np.ones(8), np.repeat(list("aabb"), 2)
    assert np.isclose(mh_ratio(d, mv, t.to_numpy(), s), 2.0)  # inside always 2x
    print("ok")
