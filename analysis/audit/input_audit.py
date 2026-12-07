"""Input audit: positional error, binning, coincident routes, estimated AADT, 2017, species.

Writes data/audit/input_audit.json and prints a summary.
"""
import json
import pickle
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

DATA = Path(__file__).parents[1] / "data"
A = DATA / "audit"
YEARS = range(2016, 2026)


def main(L=1.0):
    o = pickle.load(open(A / f"units_{L:g}mi.pkl", "rb"))
    u, d, c = o["units"], o["deer"], o["crashes"]
    r = {}

    # 1. Positional: XY implied by recorded milepost vs the recorded XY
    lix = gpd.read_file(DATA / "rate_lixels.gpkg", layer="news_map", columns=["corridor", "mile"])
    m = lix.geometry.interpolate(0.5, normalized=True)
    lix["x"], lix["y"] = m.x, m.y
    pts = gpd.GeoSeries(gpd.points_from_xy(d.SMS_X_CORD, d.SMS_Y_CORD), crs=32100).to_crs(lix.crs)
    d = d.assign(px=pts.x.to_numpy(), py=pts.y.to_numpy())
    dist, xy_unit = np.full(len(d), np.nan), np.full(len(d), -1)
    for route, g in lix.groupby("corridor"):
        rows = np.where((d.route == route).to_numpy())[0]
        if not len(rows):
            continue
        gm = g.mile.to_numpy()
        order = np.argsort(gm)
        gm, gx, gy = gm[order], g.x.to_numpy()[order], g.y.to_numpy()[order]
        meas = d.measure.to_numpy()[rows]
        ok = ~np.isnan(meas)
        x = np.interp(meas[ok], gm, gx)
        y = np.interp(meas[ok], gm, gy)
        dist[rows[ok]] = np.hypot(x - d.px.to_numpy()[rows[ok]], y - d.py.to_numpy()[rows[ok]])
        # unit implied by XY: nearest lixel on the same route
        _, j = cKDTree(np.c_[gx, gy]).query(np.c_[d.px.to_numpy()[rows], d.py.to_numpy()[rows]])
        xy_unit[rows] = np.floor(gm[j] / L).astype(int)
    placed = d.unit.to_numpy() >= 0
    w = np.array([u.w.iat[i] if i >= 0 else -1 for i in d.unit])
    same = (w == xy_unit)[placed]
    r["position"] = {"deer_placed_by_milepost": float(placed.mean()),
                     "median_m_xy_vs_milepost": float(np.nanmedian(dist)),
                     "p90_m": float(np.nanpercentile(dist, 90)), "p99_m": float(np.nanpercentile(dist, 99)),
                     "share_over_500m": float(np.nanmean(dist > 500)),
                     "share_same_1mi_unit_xy_vs_milepost": float(same.mean())}

    # 2. Binning: decimals of recorded mileposts
    mp = d.measure.dropna()
    raw = pd.read_excel(Path(__file__).parents[2] / "502_project1" / "CarcassData2016-2025.xlsx",
                        usecols=["Milepost"])
    dec = (pd.to_numeric(raw.Milepost, errors="coerce").dropna() * 10 % 1).round(6)
    r["binning"] = {"share_mileposts_on_0.1_grid": float((dec.isin([0.0, 1.0])).mean()),
                    "carcasses_per_occupied_0.1mi_bin": float(d.groupby(["route", (d.measure * 10).round()]).size().mean())}

    # 3. Coincident / unplaced routes
    un = d[~placed]
    cal_routes = set(o["calibration"].CORRIDOR)
    r["unplaced"] = {"deer_unplaced": int((~placed).sum()),
                     "route_not_in_traffic_layer": int((~un.route.isin(cal_routes)).sum()),
                     "milepost_outside_route_or_not_state_maintained": int(un.route.isin(cal_routes).sum()),
                     "top_unplaced_routes": un.route.value_counts().head(6).to_dict(),
                     "coincident_segments": o["calibration"].COIN_RT.str.strip().replace("", np.nan).value_counts().to_dict()}

    # 4. Exposure quality
    mv = u[[f"mvmt_{y}" for y in YEARS]].sum(axis=1)
    r["exposure"] = {"mvmt_share_from_estimated_2025_aadt": float((u.est_share * mv).sum() / mv.sum()),
                     "mvmt_share_with_full_count_history": float((u.observed_hist * mv).sum() / mv.sum()),
                     "units_missing_mvmt": int((mv <= 0).sum())}

    # 5. 2017 and recording timing
    dd = d[placed]
    by_year = dd.groupby("year").Quantity.sum()
    cr_year = c[c.unit >= 0].groupby("year").size()
    month = dd.groupby([dd.year, dd.date.dt.month]).Quantity.sum().unstack(fill_value=0)
    r["timing"] = {"deer_by_year": by_year.astype(int).to_dict(), "crashes_by_year": cr_year.astype(int).to_dict(),
                   "carcass_per_crash_by_year": (by_year / cr_year).round(2).dropna().to_dict(),
                   "2017_apr_to_sep": int(month.loc[2017, 4:9].sum()), "other_years_apr_to_sep_mean": float(month.drop(2017).loc[:, 4:9].sum(axis=1).mean()),
                   "share_weekday_pickups": float((dd.date.dt.dayofweek < 5).mean())}

    # 6. Species
    sp = dd.groupby(["unit", "species"]).Quantity.sum().unstack(fill_value=0).reindex(range(len(u)), fill_value=0)
    rate = sp.div(mv.replace(0, np.nan), axis=0)
    ok = mv > 1
    top = lambda s: set(s[ok].nlargest(int(0.01 * ok.sum())).index)
    r["species"] = {"totals": sp.sum().astype(int).to_dict(),
                    "spearman_unit_counts_mule_vs_whitetail": float(spearmanr(sp.mule, sp.whitetail)[0]),
                    "top1pct_rate_overlap_mule_whitetail": len(top(rate.mule) & top(rate.whitetail)) / max(1, len(top(rate.mule))),
                    "mule_share_by_system": (dd.join(u[["sys"]], on="unit").groupby("sys").species.apply(lambda s: (s == "mule").mean()).round(3).to_dict())}

    # 7. Duplicates
    dup = d.drop(columns=["source_row", "px", "py"]).duplicated()
    r["duplicates"] = {"exact_duplicate_rows": int(dup.sum())}

    json.dump(r, open(A / "input_audit.json", "w"), indent=1, default=str)
    print(json.dumps(r, indent=1, default=str))


if __name__ == "__main__":
    main()
