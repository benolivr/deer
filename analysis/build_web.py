"""Export the data behind benoliver.dev/deer: one PMTiles file and one JSON file.

Reuses the notebook's own modules, so every class on the website is the class the notebook draws.

    uv run python build_web.py          # writes web/deer.pmtiles and web/data.json (~2 min)

Tile layers: `lix` (160 m lixels, zoom 9+) and `str` (1-mile stretches, zoom 4-8). Both carry the
same integer codes, decoded in web/index.html:
    rc, cc  rate / count class: 0 none or too little traffic, 1-5 = <p50, p50-75, p75-90, p90-99, top 1%
    sh      traffic shift: 0 not rated, 1 much lower ... 3 about the same ... 5 much higher
    mo      12-character string of monthly rate classes (0-5), whole-year breaks, 2017 left out
    pt      seasonal pattern: 0 follows the state or too few, 1 winter-heavy, 2 November spike, 3 stronger
    sw      swing (worst 3 months / whole year), only where pt > 0
    sp      species mix: 0 too few, 1 mostly whitetail ... 3 typical ... 5 mostly mule deer
    sid     stretch id, key into data.json["stretches"]
"""
import json
import subprocess
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

import build_rate_lixels as B
import hunting_zones as H
import seasonal_swing as S
from build_news_layer import attach, route_attributes

OUT = Path(__file__).parent / "web"
SHIFT_BREAKS = [-30, -10, 10, 30]          # percentile points
MULE_BREAKS = [0.12, 0.22, 0.35, 0.50]     # statewide share is 27%, inside "typical"
MIN_SPECIES = 10.0                          # kernel-weighted carcasses, as in View 7
PLACES = B.DATA / "tl_2024_30_place.zip"  # www2.census.gov/geo/tiger/TIGER2024/PLACE/
HALVES = B.DATA / "audit" / "stretch_halves.pkl"
NEAR_MI = 12                                # name a town in the popup only if it's this close


def classes(v, ok, breaks):
    """1-5 by breaks (same side as B.tier), 0 where not drawn or no carcasses."""
    c = np.searchsorted(breaks, v, side="left") + 1
    c[~ok | ~(v > 0)] = 0
    return c


def tier_digit(names):
    return pd.Series(names).str[0].astype(int).to_numpy()


def lixel_codes(master, SW):
    lix, D, T = SW["lix"], SW["D"], SW["T"]
    drawn = (master.mvmt_k >= B.MIN_MVMT).to_numpy()
    rate, deer_k = master.rate.to_numpy(), master.deer_k.to_numpy()
    t_rate, rate_breaks = B.tier(rate, drawn)
    t_count, count_breaks = B.tier(deer_k, np.ones(len(lix), bool))
    rc, cc = classes(rate, drawn, rate_breaks), classes(deer_k, np.ones(len(lix), bool), count_breaks)
    # the web classes must be the notebook's classes
    assert (rc == tier_digit(t_rate)).all() and (cc == tier_digit(t_count)).all()

    rated = drawn & (deer_k > 0)
    pct = lambda v: pd.Series(v[rated]).rank(pct=True).to_numpy() * 100
    sh = np.zeros(len(lix), int)
    sh[rated] = np.searchsorted(SHIFT_BREAKS, pct(rate) - pct(deer_k)) + 1

    with np.errstate(invalid="ignore", divide="ignore"):
        mo = np.stack([classes(D[:, m] / T[:, m], T[:, m] >= B.MIN_MVMT / 12, rate_breaks) for m in range(12)], 1)
    st = S.swing_test(SW)
    lab, _ = S.regimes(SW, 3)
    sig = st.sig.to_numpy()
    pt = np.where(sig, lab + 1, 0)

    tot = D.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = SW["D_mule"].sum(1) / tot
    sp = np.where(tot >= MIN_SPECIES, np.searchsorted(MULE_BREAKS, share) + 1, 0)

    speed, _ = H.speed_limits(lix)
    codes = pd.DataFrame({"rc": rc, "cc": cc, "sh": sh, "pt": pt, "sw": np.where(sig, st.swing.round(1), 0),
                          "sp": sp, "mo": ["".join(map(str, r)) for r in mo]})
    stats = {"rate_breaks": rate_breaks, "count_breaks": count_breaks, "sig": sig, "lab": lab, "speed": speed,
             "drawn": drawn, "pattern_miles": {}}
    mi = lix.geometry.length.to_numpy() / 1609.344
    for j, name in enumerate(S.REGIME_NAMES):
        stats["pattern_miles"][name] = round(float(mi[sig & (lab == j)].sum()))
    return codes, stats


def stretch_table(lix, codes, master, SW, stats, places):
    """1-mile stretches: what the popup says, and the low-zoom tile features."""
    sid = pd.factorize(lix.corridor.astype(str) + ":" + np.floor(lix.mile).astype(int).astype(str))[0]
    attr = attach(lix, route_attributes())
    df = pd.DataFrame({"sid": sid, "route": attr["SIGN_ROUTE"], "county": attr["COUNTY"],
                       "rate": np.where(stats["drawn"], master.rate, np.nan), "deer_k": master.deer_k,
                       "pt": codes.pt, "sw": codes.sw, "speed": stats["speed"], "mile": lix.mile.to_numpy()})
    D, T = SW["D"], SW["T"]

    # raw carcasses (2017 left out, as everywhere else on the page) by stretch and month
    d = SW["deer"]
    d_sid = sid[d.lixel.to_numpy()]
    months = np.zeros((sid.max() + 1, 12), int)
    np.add.at(months, (d_sid, d.date.dt.month.to_numpy() - 1), d.Quantity.to_numpy())
    mule = np.bincount(d_sid, (d.species == "mule") * d.Quantity, minlength=sid.max() + 1)

    g = df.groupby("sid")
    mode = lambda s: s.dropna().mode().iat[0] if s.notna().any() else None
    out = pd.DataFrame({
        "route": g.route.agg(mode), "county": g.county.agg(mode), "speed": g.speed.agg(lambda s: int(s.mode().iat[0])),
        "rate": g.rate.mean(), "deer_k": g.deer_k.mean(),
        "pt": g.pt.agg(lambda s: int(s[s > 0].mode().iat[0]) if (s > 0).mean() >= 0.5 else 0),
        "sw": g.sw.max(), "mile": np.floor(g.mile.min()).astype(int)})
    out["rc"] = classes(out.rate.fillna(0).to_numpy(), out.rate.notna().to_numpy(), stats["rate_breaks"])
    out["cc"] = classes(out.deer_k.to_numpy(), np.ones(len(out), bool), stats["count_breaks"])
    out.loc[out.route.isna(), "route"] = lix.corridor.groupby(sid).first()[out.route.isna()]

    # monthly classes and species mix from the stretch's summed kernels
    Ds, Ts = (np.add.reduceat(M[np.argsort(sid, kind="stable")], np.r_[0, np.flatnonzero(np.diff(np.sort(sid))) + 1])
              for M in (D, T))
    n_lix = np.bincount(sid)
    with np.errstate(invalid="ignore", divide="ignore"):
        mo = np.stack([classes(Ds[:, m] / Ts[:, m], Ts[:, m] / n_lix >= B.MIN_MVMT / 12, stats["rate_breaks"])
                       for m in range(12)], 1)
        Dms = np.add.reduceat(SW["D_mule"][np.argsort(sid, kind="stable")],
                              np.r_[0, np.flatnonzero(np.diff(np.sort(sid))) + 1]).sum(1)
        share = Dms / Ds.sum(1)
    out["mo"] = ["".join(map(str, r)) for r in mo]
    out["sp"] = np.where(Ds.sum(1) / n_lix >= MIN_SPECIES, np.searchsorted(MULE_BREAKS, share) + 1, 0)
    out["sh"] = pd.Series(codes.sh.to_numpy()).groupby(sid).agg(
        lambda s: int(s[s > 0].mode().iat[0]) if (s > 0).any() else 0).to_numpy()

    geom = lix.geometry.groupby(sid).agg(lambda s: s.union_all())
    st = gpd.GeoDataFrame(out, geometry=gpd.GeoSeries(geom.values, index=geom.index, crs=lix.crs))

    # nearest town, for "near Simms" in the popup
    mid = st.geometry.interpolate(0.5, normalized=True)
    pts = gpd.GeoDataFrame(geometry=mid, crs=lix.crs).sjoin_nearest(places[["name", "geometry"]], distance_col="dist")
    pts = pts[~pts.index.duplicated()]
    near = np.where(pts.dist.to_numpy() <= NEAR_MI * 1609.344, pts.name.to_numpy(), None)
    ll = gpd.GeoSeries(mid, crs=lix.crs).to_crs(4326)  # where "show on map" and town search fly to
    # the same stretch's classes refit on 2016-2021 and on 2022-2025 alone (audit/backtest_web.py)
    h = pd.read_pickle(HALVES)
    assert (h["sid"] == sid).all(), "rerun audit/backtest_web.py: stretch ids changed"

    popup = {int(i): [r.route, (r.county or "").title(), near[k], int(months[i].sum()), months[i].tolist(),
                      int(round(100 * mule[i] / months[i].sum())) if months[i].sum() else None,
                      int(r.speed), int(r.cc), int(r.rc), int(r.pt), round(ll.iloc[k].x, 4), round(ll.iloc[k].y, 4),
                      [int(h["train_cc"][i]), int(h["test_cc"][i]), int(h["train_rc"][i]), int(h["test_rc"][i])]]
             for k, (i, r) in enumerate(st.iterrows())}
    return sid, st, popup


def headline_numbers(master, SW, lix, stats, codes):
    mi = lix.geometry.length.to_numpy() / 1609.344
    d = SW["deer"]
    n_years = d.year.nunique()
    # top 1% of road miles by count, share of all carcasses picked up
    o = np.argsort(-master.deer_k.to_numpy())
    top = o[: np.searchsorted(np.cumsum(mi[o]), 0.01 * mi.sum())]
    D, T = SW["D"], SW["T"]
    state_rel = (D.sum(0) / D.sum()) / (T.sum(0) / T.sum())
    species_rel = {sp: S.rates(SW[f"D_{k}"].sum(0, keepdims=True), T.sum(0, keepdims=True))[0].round(2).tolist()
                   for sp, k in (("mule", "mule"), ("whitetail", "white"))}

    def top1(Dx):
        r = Dx.sum(1) / T.sum(1); ok = T.sum(1) >= B.MIN_MVMT
        return ok & (r >= np.percentile(r[ok & (r > 0)], 99))
    tm, tw = top1(SW["D_mule"]), top1(SW["D_white"])

    deer_c, mv_c = master.deer.to_numpy(float), master.mvmt.to_numpy()
    sp_eff = H.speed_effect(lix, deer_c, mv_c, stats["speed"])
    stops = pd.read_pickle(Path(__file__).parent / "data/nb_cache/speeding_stops.pkl")[0]
    mid = SW["mid"]
    stop_rate = (S.kernel_matrix(mid, lix.sigma_m.to_numpy()) @ stops) / master.mvmt_k.to_numpy()
    top1_rate = codes.rc.to_numpy() == 5
    return {
        "years": f"{d.year.min()}-{d.year.max()}", "n_years": int(n_years), "deer": int(d.Quantity.sum()),
        "deer_per_day": round(d.Quantity.sum() / n_years / 365, 1),
        "top1_share": round(float(master.deer.to_numpy()[top].sum() / master.deer.sum()), 3),
        "miles": round(float(mi.sum())),
        "state_month": state_rel.round(2).tolist(), "species_month": species_rel,
        "mule_share": round(float(SW["D_mule"].sum() / D.sum()), 3),
        "species_top1_miles": {"mule": round(float(mi[tm].sum())), "whitetail": round(float(mi[tw].sum())),
                               "shared": round(float(mi[tm & tw].sum()), 1)},
        "pattern_miles": stats["pattern_miles"],
        "speed_ratio": {b: [round(r.ratio, 2), round(r.lo, 2), round(r.hi, 2)] for b, r in sp_eff.iterrows()},
        "stops_per_mvmt": {"top1": round(float(np.median(stop_rate[top1_rate])), 1),
                           "all": round(float(np.median(stop_rate[stats["drawn"]])), 1)},
    }


def check_story(popup, n_years):
    """The claims typed into web/index.html's story cards; a rebuild that breaks one fails here."""
    S = list(popup.values())  # [route, county, near, n, months, mule, speed, cc, rc, pt, lon, lat, halves]
    on = lambda route, towns: [r for r in S if route in r[0].split("/") and r[2] in towns]
    flathead = on("US-93", {"Somers", "Lakeside"})
    assert round(max(r[3] for r in flathead) / n_years) == 36, "card 2: 'up to 36 deer a year on a single mile'"
    sun = on("MT-200", {"Fort Shaw", "Simms", "Sun River", "Vaughn"})
    assert any(r[7] == 5 and r[8] == 5 for r in sun), "card 5: MT-200 'among the worst 1% on both maps'"
    assert any(r[8] == 5 and r[7] <= 3 for r in on("MT-21", {"Simms", "Gilman"})), "card 5: MT-21 top 1% per trip, few deer"
    kal = [r for route in ("US-93", "US-2", "MT-35") for r in on(route, {"Kalispell", "Evergreen", "Columbia Falls", "Somers"})]
    assert sum(r[7] >= 4 and r[8] <= 2 for r in kal) >= 10, "card 4: Kalispell roads 'lots of deer, lower risk per trip'"


def search_index(st, places):
    """Towns (centroids) and signed routes (bounding boxes), lon/lat, for the search box."""
    p = places.to_crs(4326)
    towns = [{"n": n, "c": [round(g.x, 4), round(g.y, 4)]} for n, g in zip(p.name, p.geometry.centroid)]
    r = st.assign(route=st.route.str.split("/")).explode("route")  # "I-15/US-89" is on both roads
    r = r[r.route.str.match(r"^(I|US|MT|S)-\d", na=False)].to_crs(4326)
    roads = [{"n": k, "b": [round(v, 4) for v in g.total_bounds]} for k, g in r.groupby("route")]
    return {"towns": sorted(towns, key=lambda t: t["n"]), "roads": sorted(roads, key=lambda t: t["n"])}


def route_points(st):
    """Shield positions: the middle of every 5th mile of each signed route; every 25th is shown zoomed out."""
    r = st.assign(route=st.route.str.split("/").str[0])  # I-15/US-89: the interstate's shield
    m = r.route.str.extract(r"^(I|US|MT|S)-(\d+)$")
    r = r.assign(net=m[0], ref=m[1]).dropna(subset=["net"])
    r = r[r.mile % 5 == 2]
    pts = r.geometry.interpolate(0.5, normalized=True)
    return gpd.GeoDataFrame({"net": r.net, "ref": r.ref, "major": (r.mile % 25 == 12).astype(int)}, geometry=pts, crs=st.crs)


TIER = ["#a7a7a7", "#2d70b7", "#38c266", "#e2dc38", "#ff5e12", "#af0000"]  # same turbo classes as the page
TIER_W = [0.3, 0.5, 0.7, 0.9, 1.2, 1.8]
STATE = "zip://" + str(Path(__file__).parent.parent / "502_project1/MontanaStateBoundary.zip") + "!State.gdb"


def write_images(st):
    """The statewide map shown if the interactive map can't load."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    state = gpd.read_file(STATE).to_crs(st.crs)

    def draw(ax):
        state.boundary.plot(ax=ax, color="#6b6560", lw=0.8)
        for c in range(6):  # worst classes drawn last, on top
            g = st[st.cc == c]
            g.plot(ax=ax, color=TIER[c], lw=TIER_W[c] * 2)
        ax.set_axis_off(); ax.set_aspect("equal")

    fig, ax = plt.subplots(figsize=(16, 10), dpi=100)
    fig.patch.set_facecolor("#fff9ec")
    draw(ax)
    fig.savefig(OUT / "fallback.png", bbox_inches="tight", facecolor=fig.get_facecolor(), pad_inches=0.1)
    plt.close(fig)

    # the header picture (web/hero*.webp) and the link preview (web/og.png) are screenshots of the live page:
    # see capture_hero.py and capture_og.py


def write_tiles(lix, codes, sid, st):
    gp = OUT / "tiles_src.gpkg"
    gp.unlink(missing_ok=True)
    l = gpd.GeoDataFrame(codes.assign(sid=sid), geometry=lix.geometry.values, crs=lix.crs)
    l.to_file(gp, layer="lix")
    s = st[["rc", "cc", "sh", "pt", "sw", "sp", "mo", "geometry"]].reset_index(names="sid")
    s.to_file(gp, layer="str")
    route_points(st).to_file(gp, layer="rt")
    conf = {"lix": {"minzoom": 9, "maxzoom": 12}, "str": {"minzoom": 4, "maxzoom": 8}, "rt": {"minzoom": 4, "maxzoom": 12}}
    out = OUT / "deer.pmtiles"
    out.unlink(missing_ok=True)
    subprocess.run(["ogr2ogr", "-f", "PMTiles", str(out), str(gp), "-dsco", "MINZOOM=4", "-dsco", "MAXZOOM=12",
                    "-dsco", f"CONF={json.dumps(conf)}", "-dsco", "MAX_SIZE=600000"], check=True)
    gp.unlink()
    return out


def main():
    OUT.mkdir(exist_ok=True)
    master = gpd.read_file(B.DATA / "rate_lixels.gpkg", layer="lixels_master")
    SW = S.load()
    lix = SW["lix"]
    assert len(lix) == len(master)
    # every Census place, unincorporated communities included (Simms, Fort Shaw), not just city limits
    places = gpd.read_file(PLACES)
    places = places[places.CLASSFP.isin(["C1", "C8", "U1", "U2"])].to_crs(lix.crs)
    places["name"] = places.NAME.replace({"Anaconda-Deer Lodge County": "Anaconda",
                                          "Butte-Silver Bow (balance)": "Butte"})

    codes, stats = lixel_codes(master, SW)
    sid, st, popup = stretch_table(lix, codes, master, SW, stats, places)
    nums = headline_numbers(master, SW, lix, stats, codes)
    check_story(popup, nums["n_years"])
    data = {"numbers": nums, "stretches": popup, "search": search_index(st, places)}
    (OUT / "data.json").write_text(json.dumps(data, separators=(",", ":"), default=lambda o: o.item()))
    t = write_tiles(lix, codes, sid, st)
    write_images(st)
    print(json.dumps(nums, indent=1, default=lambda o: o.item()))
    print(f"{t.name} {t.stat().st_size / 1e6:.1f} MB, data.json {(OUT / 'data.json').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
