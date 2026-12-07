"""Analysis units for the methods audit, built from route + reference post as recorded.

Each unit is a fixed-length window (default 1 mile) of route measure on state-maintained
I/N/P/S/X routes. Carcasses and crashes are located by their recorded reference post,
converted to route measure through MDT's segment calibration (reference post -> measure).
XY coordinates are used only to audit that conversion.

Output: data/audit/units_<L>mi.pkl, a dict with
  units    one row per window: corridor, w (window index), length, mvmt_<year>, covariates
  deer     one row per carcass: corridor, measure, unit index, year, species, quantity
  crashes  one row per reported crash: corridor, measure, unit index, year
"""
import pickle
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parents[1]))
from carcass_seasons import load_deer  # noqa: E402

DATA = Path(__file__).parents[1] / "data"
OUT = DATA / "audit"
SYSTEMS = ("I", "N", "P", "S", "X")
YEARS = range(2016, 2026)
P1 = Path(__file__).parents[1] / "data" / "project1" / "MT_wvc_lixels_master_99.gpkg"


def rp(s):
    """'080+0.0783' -> 80.0783 (reference marker + miles past it)."""
    try:
        a, b = str(s).split("+")
        return float(a) + float(b)
    except ValueError:  # blank or malformed reference post
        return np.nan


def calibration():
    """Segment table with reference-post and measure ranges, plus yearly AADT."""
    seg = gpd.read_file(DATA / "mdt_traffic.gpkg", layer="segments", ignore_geometry=True)
    ex = gpd.read_file(DATA / "exposure.gpkg", ignore_geometry=True)
    seg["CORR_MIOFF"] = pd.to_numeric(seg.CORR_MIOFF)
    seg["CORR_ENDMI"] = pd.to_numeric(seg.CORR_ENDMI)
    seg["r0"], seg["r1"] = seg.CORR_MP.map(rp), seg.CORR_ENDMP.map(rp)
    seg["sys"] = seg.DEPT_ID.str.extract(r"^([A-Z]+)")[0]
    seg["estimated"] = seg.TYC_ACTEST.eq("E")
    keep = ["CORRIDOR", "CORR_MIOFF", "CORR_ENDMI", "r0", "r1", "sys", "estimated",
            "NUM_LANES", "FACTOR_GRP", "TYC_AADT", "COIN_RT"]
    s = seg[keep].merge(ex[["CORRIDOR", "CORR_MIOFF", *[f"aadt_{y}" for y in YEARS], "aadt_history_observed"]],
                        on=["CORRIDOR", "CORR_MIOFF"], how="inner", validate="1:1")
    return s.sort_values(["CORRIDOR", "CORR_MIOFF"]).reset_index(drop=True)


def rp_to_measure(cal, route, post, tol=0.05):
    """Recorded reference post -> route measure; NaN where no segment covers it."""
    out = np.full(len(route), np.nan)
    groups = {k: g for k, g in cal.groupby("CORRIDOR")}
    route, post = pd.Series(route).fillna("").astype(object).to_numpy(), np.asarray(post, float)
    for r in np.unique(route):
        if r not in groups:
            continue
        g = groups[r]
        r0, r1, m0, m1 = (g[c].to_numpy() for c in ("r0", "r1", "CORR_MIOFF", "CORR_ENDMI"))
        idx = np.where(route == r)[0]
        for i in idx:
            hit = np.where((r0 - tol <= post[i]) & (post[i] <= r1 + tol))[0]
            if len(hit):
                j = hit[0]
                f = 0.0 if r1[j] == r0[j] else np.clip((post[i] - r0[j]) / (r1[j] - r0[j]), 0, 1)
                out[i] = m0[j] + f * (m1[j] - m0[j])
    return out


def windows(cal, state_mnt, L):
    """Split segments at window boundaries; allocate length and MVMT to windows."""
    rows = []
    for r in cal.itertuples():
        a, b = r.CORR_MIOFF, r.CORR_ENDMI
        for w in range(int(np.floor(a / L)), int(np.ceil(b / L))):
            lo, hi = max(a, w * L), min(b, (w + 1) * L)
            if hi > lo:
                rows.append((r.CORRIDOR, w, hi - lo, r.Index))
    p = pd.DataFrame(rows, columns=["corridor", "w", "len", "seg"])
    p = p.join(cal, on="seg")
    mid = (p.w + 0.5) * L
    p = p[state_mnt(p.corridor, mid) & p.sys.isin(SYSTEMS)]
    for y in YEARS:
        days = 366 if y % 4 == 0 else 365
        p[f"mvmt_{y}"] = p[f"aadt_{y}"] * p.len * days / 1e6
    lw = lambda c: (p[c] * p.len).groupby([p.corridor, p.w]).sum() / p.groupby(["corridor", "w"]).len.sum()
    g = p.groupby(["corridor", "w"])
    u = pd.DataFrame({"len": g.len.sum(), **{f"mvmt_{y}": g[f"mvmt_{y}"].sum() for y in YEARS},
                      "aadt": lw("TYC_AADT"), "lanes": lw("NUM_LANES"),
                      "est_share": lw("estimated"), "observed_hist": lw("aadt_history_observed"),
                      "sys": g.sys.agg(lambda s: s.mode().iat[0]),
                      "factor_grp": g.FACTOR_GRP.agg(lambda s: s.mode().iat[0])}).reset_index()
    return u


def state_maintained_lookup():
    a = pd.read_csv(DATA / "mdt_route_attributes.csv", dtype={"MAINT_SECT": str, "SIGN_ROUTE": str})
    groups = {k: g.sort_values("BEGIN_MILE") for k, g in a.groupby("ROUTE_ID")}

    def look(col, route, mile):
        out = np.full(len(route), None, object)
        route, mile = pd.Series(route).fillna("").astype(object).to_numpy(), np.asarray(mile, float)
        for r in np.unique(route):
            if r not in groups:
                continue
            g = groups[r]
            idx = np.where(route == r)[0]
            j = np.clip(np.searchsorted(g.BEGIN_MILE.to_numpy(), mile[idx], side="right") - 1, 0, None)
            ok = mile[idx] <= g.END_MILE.to_numpy()[j] + 0.1
            out[idx] = np.where(ok, g[col].to_numpy(object)[j], None)
        return out

    return look


def add_geometry_covariates(units, L):
    """Midpoint XY from the lixel layer; TRI; old Project 1 distance to water and speed limit."""
    lix = gpd.read_file(DATA / "rate_lixels.gpkg", layer="news_map",
                        columns=["corridor", "mile", "tri"])
    lix["w"] = np.floor(lix.mile / L).astype(int)
    c = lix.geometry.interpolate(0.5, normalized=True)
    lix["x"], lix["y"] = c.x, c.y
    g = lix.groupby(["corridor", "w"]).agg(x=("x", "median"), y=("y", "median"), tri=("tri", "mean"))
    units = units.join(g, on=["corridor", "w"])
    # windows with no in-state lixel (a short Wyoming stretch): interpolate along the route
    units = units.sort_values(["corridor", "w"])
    for col in ("x", "y"):
        units[col] = units.groupby("corridor")[col].transform(lambda s: s.interpolate(limit_direction="both"))
    units = units.sort_index()
    old = gpd.read_file(P1, columns=["dist_to_perennial_water_m", "SpeedLimit"])
    oc = old.geometry.interpolate(0.5, normalized=True)
    have = units.x.notna().to_numpy()
    d, j = cKDTree(np.c_[oc.x, oc.y]).query(units.loc[have, ["x", "y"]].to_numpy())
    for col, src in (("dist_water_m", "dist_to_perennial_water_m"), ("speed", "SpeedLimit")):
        v = np.full(len(units), np.nan)
        v[have] = np.where(d < 200, old[src].to_numpy()[j], np.nan)
        units[col] = v
    return units


def build(L=1.0):
    cal = calibration()
    look = state_maintained_lookup()
    sm = lambda route, mile: pd.Series(look("STATE_MNT", route, mile), index=route.index).eq("Yes")
    u = windows(cal, sm, L)
    u["maint_sect"] = look("MAINT_SECT", u.corridor, (u.w + 0.5) * L)
    u["county"] = look("COUNTY", u.corridor, (u.w + 0.5) * L)
    u["sign_route"] = look("SIGN_ROUTE", u.corridor, (u.w + 0.5) * L)
    u = add_geometry_covariates(u, L)
    key = {k: i for i, k in enumerate(zip(u.corridor, u.w))}

    d = load_deer()
    d["route"] = d["Route Name"].astype(str).str.replace(r"D$", "A", regex=True)
    d["measure"] = rp_to_measure(cal, d.route, pd.to_numeric(d.Milepost, errors="coerce"))
    d["year"] = d.date.dt.year
    d["species"] = np.where(d["Animal Type"].str.upper().str.contains("MULE"), "mule", "whitetail")
    d["unit"] = [key.get((r, int(np.floor(m / L))), -1) if m == m else -1 for r, m in zip(d.route, d.measure)]

    c = gpd.read_file(DATA / "mdt_animal_crashes.gpkg", ignore_geometry=True)
    c["route"] = c.ALTIS_ROUTE_ID.str.replace(r"D$", "A", regex=True)
    c["measure"] = rp_to_measure(cal, c.route, c.RP_OFFSET.map(rp))
    c["year"] = c.CRASH_YEAR.astype(int)
    c["unit"] = [key.get((r, int(np.floor(m / L))), -1) if m == m else -1 for r, m in zip(c.route, c.measure)]

    deer = d[["source_row", "route", "measure", "unit", "year", "date", "species", "Quantity",
              "SMS_X_CORD", "SMS_Y_CORD"]]
    out = {"L": L, "units": u, "deer": deer, "crashes": c[["route", "measure", "unit", "year", "CRASH_MONTH"]],
           "calibration": cal}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"units_{L:g}mi.pkl", "wb") as f:
        pickle.dump(out, f)
    return out


if __name__ == "__main__":
    L = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    o = build(L)
    u, d, c = o["units"], o["deer"], o["crashes"]
    print(f"{len(u):,} units, {u.len.sum():,.0f} mi; deer placed {(d.unit >= 0).mean():.3f}; "
          f"crashes placed {(c.unit >= 0).mean():.3f}")
    assert u.len.max() <= L + 1e-9 and (u.len > 0).all()
