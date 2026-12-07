"""How much does traffic-count error move the "risk for each mile you drive" map?

Raw material: MDT's count-site AADT histories (data/mdt_traffic.gpkg, layer count_sites), which
flag each year's AADT as counted (A, from a ~48-hour count factored to a year) or estimated (E,
grown from an older count). 111 continuous count stations (CCS) count every day of the year.

Error model, all estimated from those histories:
  short-term count error  s_c^2 = (var of 1-year log change at short-term sites counted both years
                                  - same at continuous stations, where counts are exact) / 2
  estimate drift          s_d(k)^2 = var of k-year log change between two real counts,
                                  minus 2 s_c^2 and the statewide trend
  a year's error          counted: s_c;  estimated d years from the nearest count: sqrt(s_c^2 + s_d(d)^2)
Draws: one lognormal multiplier per site and year, applied to that year's MVMT on every lixel the
site covers; rate classes recomputed; 200 draws.

Writes data/audit/exposure_error.json and data/audit/p_top1_exposure.npy (per lixel).
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
import seasonal_swing as S  # noqa: E402
from backtest_web import TEST, TRAIN, counts, fit, yearly_mvmt  # noqa: E402

A = ROOT / "data" / "audit"
YEARS = list(range(2014, 2026))
N_DRAWS = 200


def histories():
    g = gpd.read_file(ROOT / "data" / "mdt_traffic.gpkg", layer="count_sites", ignore_geometry=True)
    aadt = pd.DataFrame({y: pd.to_numeric(g[f"AADT_{y % 100}"], errors="coerce") for y in YEARS})
    flag = pd.DataFrame({y: g[f"SOURCE_{y % 100}"].astype(str).str.extract(r"\((\w)\)")[0] for y in YEARS})
    aadt.index = flag.index = g.SITE_ID
    return aadt.where(aadt > 0), flag, g.set_index("SITE_ID").SITE_TYPE.eq("CCS Site")


def k_year_changes(aadt, flag, sites, k):
    """Log AADT change over k years between two counted years, statewide trend removed."""
    out = []
    for y in YEARS[:-k]:
        ok = sites & flag[y].eq("A") & flag[y + k].eq("A")
        r = np.log(aadt.loc[ok, y + k] / aadt.loc[ok, y]).dropna()
        out.append(r - r.median())
    return pd.concat(out)


def error_model(aadt, flag, ccs):
    var1_short = k_year_changes(aadt, flag, ~ccs, 1).var()
    var1_ccs = k_year_changes(aadt, flag, ccs, 1).var()
    s_c2 = max((var1_short - var1_ccs) / 2, 0.0)
    drift = {}
    for k in range(1, 7):
        v = k_year_changes(aadt, flag, ~ccs, k)
        drift[k] = {"n": int(len(v)), "sd": float(np.sqrt(max(v.var() - 2 * s_c2, 0)))}
    return float(np.sqrt(s_c2)), drift, {"var1_short": float(var1_short), "var1_ccs": float(var1_ccs)}


def year_sd(flag, ccs, s_c, drift):
    """Site x year error sd (log scale) for 2016-2025."""
    yrs = list(range(2016, 2026))
    counted = flag[YEARS].eq("A").to_numpy()
    sd = np.zeros((len(flag), len(yrs)))
    cols = np.array(YEARS)
    for j, y in enumerate(yrs):
        d = np.where(counted, np.abs(cols - y), 99).min(1)  # years to the nearest real count
        dd = np.clip(d, 1, max(drift))
        s_d = np.array([drift[int(x)]["sd"] for x in dd])
        sd[:, j] = np.where(d == 0, s_c, np.sqrt(s_c ** 2 + s_d ** 2))
    sd[ccs.to_numpy()] = 0.0  # continuous stations count every day
    return pd.DataFrame(sd, index=flag.index, columns=yrs)


def main():
    aadt, flag, ccs = histories()
    s_c, drift, raw = error_model(aadt, flag, ccs)
    sd = year_sd(flag, ccs, s_c, drift)

    SW = S.load()
    lix, mid = SW["lix"], SW["mid"]
    deer = SW["deer"]
    n = len(lix)
    mi = lix.geometry.length.to_numpy() / 1609.344
    W = S.kernel_matrix(mid, lix.sigma_m.to_numpy())
    M, yrs = yearly_mvmt(lix)
    use = [yrs.index(y) for y in TRAIN + TEST]
    y_all = counts(deer, TRAIN + TEST, n)
    base = fit(W, y_all, M[:, use].sum(1), len(use))
    top = base["rc"] == 5

    site_idx, sites = pd.factorize(lix.site_id)
    SD = sd.reindex(sites).fillna(sd.to_numpy().mean()).to_numpy()[:, use]  # sites x used years
    rng = np.random.default_rng(0)
    runs = {}
    # independent: each site-year errs on its own. shared: one error per site for every year, the
    # worst case, since estimated years are grown from the same old count
    for mode in ("independent", "shared"):
        hits, kept1, kept10 = np.zeros(n), [], []
        for _ in range(N_DRAWS):
            sdm = SD if mode == "independent" else np.repeat(SD.mean(1, keepdims=True), SD.shape[1], 1)
            z = rng.normal(0, 1, SD.shape) if mode == "independent" else np.repeat(rng.normal(0, 1, (len(SD), 1)), SD.shape[1], 1)
            e = np.exp(z * sdm - sdm ** 2 / 2)  # mean-one multiplier per site-year
            f = fit(W, y_all, (M[:, use] * e[site_idx]).sum(1), len(use))
            hits += f["rc"] == 5
            kept1.append(mi[top & (f["rc"] == 5)].sum() / mi[top].sum())
            kept10.append(mi[top & (f["rc"] >= 4)].sum() / mi[top].sum())
        runs[mode] = {"top1_rate_miles_kept": np.percentile(kept1, [5, 50, 95]).round(3).tolist(),
                      "top1_rate_miles_kept_in_top10": np.percentile(kept10, [5, 50, 95]).round(3).tolist(),
                      "top1_rate_miles_p_ge_0.9": float(mi[top & (hits / N_DRAWS >= 0.9)].sum() / mi[top].sum())}
        if mode == "shared":
            np.save(A / "p_top1_exposure.npy", hits / N_DRAWS)

    vmt = M[:, use].sum(1)
    est_share = float(np.average(SD.mean(1)[site_idx] > s_c + 1e-9, weights=vmt))
    out = {"short_term_count_sd_log": s_c, "drift_sd_log_by_years_to_count": drift, "raw_variances": raw,
           "ccs_sites": int(ccs.sum()), "short_term_sites": int((~ccs).sum()),
           "vmt_share_with_estimated_years": est_share,
           "mean_sd_log_vmt_weighted": float(np.average(SD.mean(1)[site_idx], weights=vmt)),
           **runs}
    (A / "exposure_error.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    # mean-one multiplier: exposure is unbiased on average
    z = np.random.default_rng(1).normal(0, 0.3, 200000)
    assert abs(np.exp(z - 0.045).mean() - 1) < 0.01
    main()
