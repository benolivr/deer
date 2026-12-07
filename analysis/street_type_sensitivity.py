"""Effect of adding city streets (U) and of street-type kernel rules on the hotspots.

Writes a table to data/street_type_sensitivity.csv and the plain +U version as layer
hazard_tiers_town_roads in data/rate_lixels.gpkg (run build_rate_lixels.py first). The main layers are not touched.
"""
import geopandas as gpd
import numpy as np
import pandas as pd

import build_rate_lixels as B

HALF_CITY = {"U": 0.5}
QUARTER_CITY = {"U": 0.25}
BY_TYPE = {"I": 1.25, "N": 1.0, "P": 1.0, "S": 0.85, "X": 0.85, "U": 0.5}  # illustrative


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


def estimate(lix, mid, sigma, separate_city=False):
    v = lix[["deer", "mvmt"]].to_numpy(float)
    if not separate_city:
        k = B.smooth(mid, v, sigma)
    else:
        k = np.zeros_like(v)
        for grp in (lix.system.eq("U").to_numpy(), lix.system.ne("U").to_numpy()):
            k[grp] = B.smooth(mid[grp], v[grp], sigma[grp])
    return k[:, 0] / k[:, 1], k[:, 1]


if __name__ == "__main__":
    base, bmid = network(B.SYSTEMS)
    city, cmid = network((*B.SYSTEMS, "U"))
    rural = city.system.ne("U").to_numpy()
    assert (city.corridor[rural].to_numpy() == base.corridor.to_numpy()).all()
    # anchor terrain scaling to the current network so only street type varies
    lo, hi = np.log(np.percentile(base.tri, [5, 95]))
    sig = lambda tri: B.SIGMA * (1 + B.TERRAIN_STRENGTH * (1 - 2 * np.clip((np.log(tri) - lo) / (hi - lo), 0, 1)))
    assert np.allclose(sig(base.tri), B.terrain_sigma(base.tri.to_numpy()))
    bs, cs = sig(base.tri.to_numpy()), sig(city.tri.to_numpy())

    br, bk = estimate(base, bmid, bs)
    bt, bp = B.tier(br, bk >= B.MIN_MVMT)
    bt = bt.astype(str)
    crit0 = np.char.startswith(bt, "5")
    vh0 = crit0 | np.char.startswith(bt, "4")
    mi = base.mi.to_numpy()

    def row(name, rate, mv, lix, own_city_mask):
        own, p = B.tier(rate, mv >= B.MIN_MVMT)
        own = own.astype(str)
        crit_all = np.char.startswith(own, "5")
        r, o = rate[own_city_mask], own[own_city_mask]
        crit = np.char.startswith(o, "5")
        vh = crit | np.char.startswith(o, "4")
        drawn = mv[own_city_mask] >= B.MIN_MVMT
        fixed = drawn & (r > bp[3])
        u = ~own_city_mask
        s = lambda m: mi[m].sum()
        return {"version": name, "p99": p[3], "crit_mi": lix.mi.to_numpy()[crit_all].sum(),
                "crit_mi_city": lix.mi.to_numpy()[crit_all & u].sum(),
                "kept": s(crit & crit0), "gained": s(crit & ~crit0), "lost": s(crit0 & ~crit),
                "crit_jaccard": s(crit & crit0) / s(crit | crit0),
                "vh_jaccard": s(vh & vh0) / s(vh | vh0),
                "crit_mi_fixed_breaks": s(fixed), "fixed_jaccard": s(fixed & crit0) / s(fixed | crit0),
                "tier_changed_mi": s(o != bt)}

    rows = [row("current (no city)", br, bk, base, np.ones(len(base), bool))]
    out = {}
    scale = lambda d: city.system.map(lambda x: d.get(x, 1.0)).to_numpy()
    for name, sg, sep in [("+city, same kernel", cs, False),
                          ("+city, city width x0.5", cs * scale(HALF_CITY), False),
                          ("+city, city width x0.25", cs * scale(QUARTER_CITY), False),
                          ("+city, width by street type", cs * scale(BY_TYPE), False),
                          ("+city, city and highway separate", cs, True)]:
        r, m = estimate(city, cmid, sg, sep)
        out[name] = (r, m)
        rows.append(row(name, r, m, city, rural))
    t = pd.DataFrame(rows)
    t.to_csv(B.DATA / "street_type_sensitivity.csv", index=False)
    print(t.round(3).to_string())

    r, m = out["+city, same kernel"]
    print("\nstate rate: base", base.deer.sum() / base.mvmt.sum(), "city", city.deer.sum() / city.mvmt.sum(),
          "U only", city.deer[~rural].sum() / city.mvmt[~rural].sum())
    print("U miles", city.mi[~rural].sum(), "deer assigned base/city", base.deer.sum(), city.deer.sum())
    q = (bk >= B.MIN_MVMT) & (br > 0)
    ch, w = r[rural][q] / br[q] - 1, mi[q]
    print("highway rate change %: median", np.median(ch) * 100, "p5", np.percentile(ch, 5) * 100,
          "miles down >10%:", w[ch < -.1].sum(), "up >10%:", w[ch > .1].sum())
    own = B.tier(r, m >= 1)[0].astype(str)
    print("city street tiers (mi):", pd.Series(city.mi[~rural].to_numpy()).groupby(own[~rural]).sum().round(1).to_dict())
    cr = np.char.startswith(own[rural], "5")
    for lab, q in (("gained", cr & ~crit0), ("lost", crit0 & ~cr)):
        print(lab, base[q].groupby("corridor").mi.sum().round(2).to_dict())
    layer = city.drop(columns="mi").assign(rate=r, mvmt_k=m, hazard_tier=own,
        is_town_road=~rural,
        # same colors as the main map: its breaks instead of this network's own
        hazard_tier_main_breaks=B.tier(r, m >= B.MIN_MVMT, bp)[0].astype(str))
    layer.insert(0, "lixel_id", range(len(layer)))
    layer.to_file(B.DATA / "rate_lixels.gpkg", layer="hazard_tiers_town_roads", driver="GPKG")
