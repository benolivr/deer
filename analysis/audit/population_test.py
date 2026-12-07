"""Do people or deer explain where deer are picked up, once traffic is counted?

Units: the audit's 1-mile units of state-maintained highway (units_1mi.pkl).
  people   Census 2020 block counts (POP20) within 5 km of the unit, by block internal point
           (data/census/tl_2020_30_tabblock20.zip, www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/)
  deer     FWP deer harvest per square mile of hunting district, mean of 2016-2025, mule and
           whitetail separately (data/fwp_deer_harvest_2016_2025.csv, myfwp.mt.gov harvest reports)
  in town  unit midpoint inside TIGER city limits (fwp_deer.gpkg layer city_limits)
Models: NB2 with offset log(length x years) and the audit's SPF covariates (log AADT, road
system, lanes, speed, terrain, distance to water) as the baseline; then + people, + deer, + both.
Scored by held-out log likelihood, holding out one MDT district at a time (first digit of the
maintenance section), on all units and on units outside town. Repeated with police-reported
animal crashes (2016-2024) as the outcome.

Writes data/audit/population_test.json.
"""
import json
import pickle
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.spatial import cKDTree
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import A, load  # noqa: E402
from methods import design  # noqa: E402

DATA = A.parent
RADIUS = 5000.0
MI2 = 2.58999  # km2 per square mile


def nb_loglik(y, mu, alpha):
    r = 1 / alpha
    return gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))


def people_within(u, radius=RADIUS):
    b = gpd.read_file(f"zip://{DATA / 'census' / 'tl_2020_30_tabblock20.zip'}", ignore_geometry=True,
                      columns=["INTPTLAT20", "INTPTLON20", "POP20"])
    b = b[b.POP20 > 0]
    p = gpd.GeoSeries(gpd.points_from_xy(b.INTPTLON20.astype(float), b.INTPTLAT20.astype(float)), crs=4269).to_crs(6514)
    tree = cKDTree(np.c_[p.x, p.y])
    near = tree.query_ball_point(np.c_[u.x, u.y], radius)
    pop = b.POP20.to_numpy(float)
    return np.array([pop[i].sum() for i in near]), int(pop.sum())


def deer_index(u):
    h = pd.read_csv(DATA / "fwp_deer_harvest_2016_2025.csv")
    h.columns = h.columns.str.strip()
    h = h[h.Residency.eq("SUM")]
    h["district"] = h["Hunting District"].astype(str).str.strip()
    tab = h.pivot_table(index="district", columns="Deer Species", values=["Total Harvest", "Bucks"], aggfunc="mean")
    hd = gpd.read_file(DATA / "fwp_deer.gpkg", layer="hunting_districts")
    hd["district"] = hd.DISTRICT.astype(str).str.strip()
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(u.x, u.y), crs=6514).to_crs(hd.crs)
    j = gpd.sjoin(pts, hd[["district", "AREA_MI", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated()]
    t = tab.reindex(j.district)
    area = j.AREA_MI.to_numpy()
    out = pd.DataFrame({"district": j.district.to_numpy(),
                        "mule_per_mi2": t[("Total Harvest", "md")].to_numpy() / area,
                        "white_per_mi2": t[("Total Harvest", "wt")].to_numpy() / area,
                        "bucks_per_mi2": t[("Bucks", "all_deer")].to_numpy() / area})
    return out, float(np.isfinite(out.mule_per_mi2).mean()), sorted(set(hd.district) - set(tab.index))


def in_town(u):
    c = gpd.read_file(DATA / "fwp_deer.gpkg", layer="city_limits")
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(u.x, u.y), crs=6514).to_crs(c.crs)
    j = gpd.sjoin(pts, c[["geometry"]], how="left", predicate="within")
    return j.index_right.notna().groupby(level=0).any().reindex(pts.index).to_numpy()


def fit_nb(y, X, off):
    """Nelder-Mead to get near the optimum, then BFGS to finish (Newton alone overflows here)."""
    r = sm.NegativeBinomial(y, X, offset=off).fit(method="nm", maxiter=20000, disp=0)
    return sm.NegativeBinomial(y, X, offset=off).fit(start_params=r.params, method="bfgs", maxiter=1000, disp=0)


def covariates(u, extra):
    X = design(u)
    for k in extra:
        X[k] = u[k].to_numpy()
    return X


SETS = {"traffic and road": [], "+ people": ["log_people"], "+ deer": ["log_mule", "log_white"],
        "+ people + deer": ["log_people", "log_mule", "log_white"]}


def cv(u, y, off, folds, keep, sets=SETS):
    """Held-out NB log likelihood per unit for each covariate set, one fold held out at a time."""
    out = {}
    for name, extra in sets.items():
        X = covariates(u, extra).to_numpy(float)
        ll = np.full(len(u), np.nan)
        for f in np.unique(folds[keep]):
            tr, te = keep & (folds != f), keep & (folds == f)
            r = fit_nb(y[tr], X[tr], off[tr])
            b, a = r.params[:-1], r.params[-1]
            ll[te] = nb_loglik(y[te], np.exp(X[te] @ b + off[te]), a)
        out[name] = ll
    base = out["traffic and road"]
    return {k: {"heldout_ll_per_unit": float(np.nanmean(v[keep])),
                "gain_vs_baseline_per_100_units": float(100 * np.nanmean((v - base)[keep])),
                "folds_improved": int(sum(np.nanmean((v - base)[keep & (folds == f)]) > 0
                                          for f in np.unique(folds[keep]))),
                "folds": int(len(np.unique(folds[keep])))} for k, v in out.items()}


def full_fit(u, y, off, keep):
    X = covariates(u, SETS["+ people + deer"])
    r = fit_nb(y[keep], X[keep], off[keep])
    ci = r.conf_int()
    # rate ratio for 10x more people / deer harvest, holding everything else fixed
    return {k: [round(float(10 ** r.params[k]), 2), round(float(10 ** ci.loc[k, 0]), 2), round(float(10 ** ci.loc[k, 1]), 2)]
            for k in SETS["+ people + deer"]}


def binned(v, y, m, keep, q=10):
    """Carcasses per MVMT by decile of v (rural units only), for the page figure."""
    d = pd.DataFrame({"v": v[keep], "y": y[keep], "m": m[keep]})
    d["bin"] = pd.qcut(d.v.rank(method="first"), q, labels=False)
    g = d.groupby("bin").agg(v=("v", "median"), y=("y", "sum"), m=("m", "sum"))
    return {"median_value": g.v.round(2).tolist(), "deer_per_mvmt": (g.y / g.m).round(3).tolist()}


def interaction(u, deer, y, m, off, folds, keep):
    """Is people's link to the deer rate conditional on deer? Both centred, so main effects are at the mean.

    alone        people with traffic and road only (no deer term)
    interaction  people x deer harvest per mi2 (mule + whitetail)
    by_deer_third  rate vs people within low / middle / high deer-index thirds (for the page figure)
    """
    tot = (deer.mule_per_mi2 + deer.white_per_mi2).to_numpy()
    u = u.assign(log_deer=np.log10(np.nan_to_num(tot, nan=np.nanmedian(tot)) + 0.01))
    people_mi2 = 10 ** u.log_people.to_numpy() - 1
    for k in ("log_people", "log_deer"):
        u[k] = u[k] - u.loc[keep, k].mean()
    u["people_x_deer"] = u.log_people * u.log_deer
    sets = {"traffic and road": [], "+ people": ["log_people"], "+ deer": ["log_deer"],
            "+ people + deer": ["log_people", "log_deer"],
            "+ people x deer": ["log_people", "log_deer", "people_x_deer"]}
    out = {"cv": cv(u, y, off, folds, keep, sets), "coef_per_10x": {}}
    for name in ("+ people", "+ people + deer", "+ people x deer"):
        X = covariates(u, sets[name])
        r = fit_nb(y[keep], X[keep], off[keep])
        ci = r.conf_int()
        out["coef_per_10x"][name] = {k: [round(float(10 ** r.params[k]), 2), round(float(10 ** ci.loc[k, 0]), 2),
                                         round(float(10 ** ci.loc[k, 1]), 2), float(r.pvalues[k])] for k in sets[name]}
    if m is not None:
        rate = y / np.where(m > 0, m, np.nan)
        out["spearman_rate_vs_deer"] = float(pd.Series(rate[keep]).corr(pd.Series(u.log_deer.to_numpy()[keep]), method="spearman"))
        out["spearman_rate_vs_people"] = float(pd.Series(rate[keep]).corr(pd.Series(u.log_people.to_numpy()[keep]), method="spearman"))
        third = pd.qcut(u.log_deer[keep], 3, labels=["low", "middle", "high"])
        out["by_deer_third"] = {}
        for t in ("low", "middle", "high"):
            k = keep.copy(); k[keep] = (third == t).to_numpy()
            b = binned(people_mi2, y, m, k, q=5)
            b["spearman_rate_vs_people"] = float(pd.Series(rate[k]).corr(pd.Series(u.log_people.to_numpy()[k]), method="spearman"))
            out["by_deer_third"][t] = b
    return out


def main():
    D = load()
    u = D["u"].reset_index(drop=True)
    o = pickle.load(open(A / "units_1mi.pkl", "rb"))
    c = o["crashes"]
    crash = np.bincount(c.unit[(c.unit >= 0) & c.year.between(2016, 2024)], minlength=len(u)).astype(float)

    people, state_pop = people_within(u)
    deer, matched, unmatched = deer_index(u)
    town = in_town(u)
    u["log_people"] = np.log10(people / (np.pi * (RADIUS / 1000) ** 2) * MI2 + 1)  # people per mi2
    u["log_mule"] = np.log10(deer.mule_per_mi2.fillna(deer.mule_per_mi2.median()).to_numpy() + 0.01)
    u["log_white"] = np.log10(deer.white_per_mi2.fillna(deer.white_per_mi2.median()).to_numpy() + 0.01)

    y = D["train_y"] + D["test_y"]
    m = D["train_m"] + D["test_m"]
    yrs = D["n_train_years"] + 4
    off = np.log(u.len.to_numpy() * yrs)
    off_k = np.log(u.len.to_numpy() * 9)
    folds = u.maint_sect.astype(str).str[0].to_numpy()
    ok = np.isfinite(deer.mule_per_mi2.to_numpy()) & (m > 0)
    rural = ok & ~town

    res = {"state_population_2020_in_blocks": state_pop, "units": int(len(u)), "units_matched_to_district": matched,
           "districts_without_harvest_rows": unmatched,
           "units_in_town": int(town.sum()), "carcasses_in_town_share": float(y[town].sum() / y.sum()),
           "rate_in_town_vs_rural": float((y[town & ok].sum() / m[town & ok].sum()) / (y[rural].sum() / m[rural].sum())),
           "spearman_people_vs_deer_index": float(pd.Series(people[ok]).corr(pd.Series(deer.white_per_mi2.to_numpy()[ok] + deer.mule_per_mi2.to_numpy()[ok]), method="spearman")),
           "carcasses": {"all": cv(u, y, off, folds, ok), "rural": cv(u, y, off, folds, rural)},
           "crashes": {"all": cv(u, crash, off_k, folds, ok), "rural": cv(u, crash, off_k, folds, rural)},
           "rate_ratio_per_10x": {"carcasses_all": full_fit(u, y, off, ok), "carcasses_rural": full_fit(u, y, off, rural),
                                  "crashes_rural": full_fit(u, crash, off_k, rural)},
           "binned_rural": {"people_per_mi2": binned(10 ** u.log_people.to_numpy() - 1, y, m, rural),
                            "deer_harvest_per_mi2": binned(deer.mule_per_mi2.to_numpy() + deer.white_per_mi2.to_numpy(), y, m, rural)}}
    # bucks only: less tied to doe quotas, which managers raise where deer cause trouble near towns
    u["log_bucks"] = np.log10(deer.bucks_per_mi2.fillna(deer.bucks_per_mi2.median()).to_numpy() + 0.01)
    res["bucks_only_rural"] = cv(u, y, off, folds, rural, {"traffic and road": [], "+ people": ["log_people"],
                                                            "+ bucks": ["log_bucks"], "+ people + bucks": ["log_people", "log_bucks"]})
    res["interaction_rural"] = interaction(u, deer, y, m, off, folds, rural)
    res["interaction_crashes_rural"] = interaction(u, deer, crash, None, off_k, folds, rural)
    (A / "population_test.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    # NB log likelihood sums to ~1 over the support
    assert abs(np.exp(nb_loglik(np.arange(400), 5.0, 0.7)).sum() - 1) < 1e-6
    main()
