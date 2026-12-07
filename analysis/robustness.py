"""Bandwidth, along-road distance, and empirical-Bayes versions of the whole-year map.

Baseline = the main map (terrain-scaled 2.5 km, 2D distance). Writes data/robustness.csv and
layer hazard_tiers_versions in data/rate_lixels.gpkg: one tier column per version and
n_critical = number of versions calling the lixel Critical (of n_versions).
Run after build_rate_lixels.py; a check there that the baseline matches the main layer.
"""
import geopandas as gpd
import numpy as np
import pandas as pd

import build_rate_lixels as B
from street_type_sensitivity import network

EB_STRENGTHS = (1, 3, 10)  # prior exposure, MVMT


def smooth_along(lix, sigma):
    """Kernel sums using milepost distance along the same route only."""
    v = lix[["deer", "mvmt"]].to_numpy(float)
    m = lix.mile.to_numpy() * 1609.344
    out = np.zeros_like(v)
    for rows in lix.groupby("corridor").indices.values():
        # a 1D "network": y = 0, so straight-line distance is milepost distance
        out[rows] = B.smooth(np.c_[m[rows], np.zeros(len(rows))], v[rows], sigma[rows])
    return out


def eb(deer_k, mvmt_k, mean, strength):
    r = (deer_k + strength * mean) / (mvmt_k + strength)
    return np.where(deer_k > 0, r, 0)  # keep true zeros as "No Collisions"


def compare(rate, mv, base_tier, mi):
    t, p = B.tier(rate, mv >= B.MIN_MVMT)
    t = t.astype(str)
    c, c0 = np.char.startswith(t, "5"), np.char.startswith(base_tier, "5")
    h = c | np.char.startswith(t, "4")
    h0 = c0 | np.char.startswith(base_tier, "4")
    s = lambda q: mi[q].sum()
    return t, {"p99": p[3], "crit_mi": s(c), "kept": s(c & c0), "gained": s(c & ~c0), "lost": s(c0 & ~c),
               "crit_jaccard": s(c & c0) / s(c | c0), "vh_jaccard": s(h & h0) / s(h | h0),
               "changed_mi": s(t != base_tier), "hidden_mi": s(np.char.startswith(t, "0. I"))}


if __name__ == "__main__":
    lix, mid = network(B.SYSTEMS)
    mi = lix.mi.to_numpy()
    v = lix[["deer", "mvmt"]].to_numpy(float)
    sg = B.terrain_sigma(lix.tri.to_numpy())
    mean = lix.deer.sum() / lix.mvmt.sum()

    k = {"main (2.5 km)": B.smooth(mid, v, sg)}
    for f, name in ((0.5, "bandwidth 1.25 km"), (0.75, "bandwidth 1.875 km"),
                    (1.5, "bandwidth 3.75 km"), (2.0, "bandwidth 5 km")):
        k[name] = B.smooth(mid, v, sg * f)
    k["along-road"] = smooth_along(lix, sg)
    rates = {n: (x[:, 0] / x[:, 1], x[:, 1]) for n, x in k.items()}
    b0 = k["main (2.5 km)"]
    for s in EB_STRENGTHS:
        rates[f"EB {s} MVMT"] = (eb(b0[:, 0], b0[:, 1], mean, s), b0[:, 1])

    base = B.tier(rates["main (2.5 km)"][0], b0[:, 1] >= B.MIN_MVMT)[0].astype(str)
    main = gpd.read_file(B.DATA / "rate_lixels.gpkg", layer="lixels_master", ignore_geometry=True)
    assert (main.hazard_tier.to_numpy() == base).all()
    # EB limits: zero strength is the raw rate; huge strength is the state mean
    assert np.allclose(eb(b0[:, 0], b0[:, 1], mean, 0), rates["main (2.5 km)"][0])
    assert np.allclose(eb(np.array([5.0]), np.array([2.0]), mean, 1e12), mean)
    # a uniform rate along the road stays uniform
    u = smooth_along(lix.assign(deer=lix.mvmt * 0.5), sg)
    assert np.allclose(u[:, 0] / u[:, 1], 0.5)

    tiers, rows = {}, []
    for name, (r, m) in rates.items():
        tiers[name], d = compare(r, m, base, mi)
        rows.append({"version": name, **d})
    t = pd.DataFrame(rows)
    t.to_csv(B.DATA / "robustness.csv", index=False)
    print(t.round(3).to_string())

    # one vote each for distinct model choices (not every EB strength)
    votes = ["main (2.5 km)", "bandwidth 1.25 km", "bandwidth 5 km", "along-road", "EB 3 MVMT"]
    lix["n_critical"] = sum(np.char.startswith(tiers[n], "5").astype(int) for n in votes)
    lix["n_versions"] = len(votes)
    lix["hazard_tier"] = base
    for col, n in {"tier_bw_1250": "bandwidth 1.25 km", "tier_bw_5000": "bandwidth 5 km",
                   "tier_along_road": "along-road", "tier_eb3": "EB 3 MVMT"}.items():
        lix[col] = tiers[n]
    print("\nmiles by # versions Critical:", lix.groupby("n_critical").mi.sum().round(1).to_dict())
    print(lix[lix.n_critical == len(votes)].groupby("corridor").mi.sum().round(1).sort_values().to_dict())
    c0 = lix.hazard_tier.str.startswith("5")
    per = lix[c0].groupby("corridor").apply(lambda g: pd.Series({
        "main_mi": g.mi.sum(), **{n: g.mi[np.char.startswith(tiers[n][g.index], "5")].sum() for n in votes[1:]}}))
    print(per.round(1).to_string())
    for n in votes[1:]:
        g = np.char.startswith(tiers[n], "5") & ~c0.to_numpy()
        print("gained", n, lix[g].groupby("corridor").mi.sum().round(1).sort_values().tail(6).to_dict())
    for n in ("bandwidth 1.25 km", "along-road", "EB 3 MVMT"):
        ok = (b0[:, 1] >= 1) & (rates[n][1] >= 1)
        print("spearman", n, pd.Series(rates[n][0][ok]).corr(pd.Series(rates["main (2.5 km)"][0][ok]), method="spearman"))
    lix.insert(0, "lixel_id", range(len(lix)))
    lix.drop(columns="mi").to_file(B.DATA / "rate_lixels.gpkg", layer="hazard_tiers_versions", driver="GPKG")
