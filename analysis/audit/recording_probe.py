"""Does the way carcass records are made explain any result on /deer?

Raw rows only: the MDT carcass spreadsheet (date, route, milepost, species, sex, quantity,
comment) placed on 1-mile units with maintenance sections, and police-reported animal crashes
on the same units. 2017 is left out throughout, as on the page.

  care      per section-year: share of unknown sex, whole-number mileposts, comments, batch-day entries
  breaks    per section: one change point in carcasses / (carcasses + crashes), quasi-binomial,
            Bonferroni over split years, Benjamini-Hochberg over sections
  rut       buck share of adult deer by month
  die-off   carcasses vs FWP deer harvest by FWP region and year
  salvage   FWP first-year (2013-14) salvage permits by county vs carcasses per year by county
  reruns    hotspot persistence and the people x deer interaction without flagged sections

Writes data/audit/recording_probe.json and data/audit/mdt_flag_list.csv.
"""
import json
import pickle
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import fdrcorrection

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
import carcass_seasons as C  # noqa: E402
from evaluate import A, flag  # noqa: E402

YEARS = [2016, 2018, 2019, 2020, 2021, 2022, 2023, 2024]  # crash reports end in 2024
KEYWORDS = ["SALV", "PERMIT", "TAKEN", "TOOK", "PUBLIC", "MISSING", "GONE", "HEADLESS", "NO HEAD", "ANTLER",
            "MEAT", "CUT", "BUTCHER", "EATEN", "SCAV", "OLD", "ROTTEN", "PLOW", "SNOW", "DITCH", "BACKLOG", "LATE"]
# FWP first-year salvage permits (Nov 2013-Nov 2014), as reported by the Flathead Beacon, 24 Nov 2014
SALVAGE_2014 = {"FLATHEAD": 135, "LINCOLN": 92, "MISSOULA": 83, "GALLATIN": 76, "RAVALLI": 72,
                "LEWIS AND CLARK": 46, "YELLOWSTONE": 29, "CASCADE": 24, "CARBON": 11}


def load():
    o = pickle.load(open(A / "units_1mi.pkl", "rb"))
    u, d, c = o["units"].reset_index(drop=True), o["deer"], o["crashes"]
    d = d[(d.unit >= 0)]
    raw = C.load_deer().set_index("source_row")
    d = d.join(raw[["Animal Gender", "COMMENT_STR", "Milepost"]], on="source_row")
    d["sect"] = u.maint_sect.astype(str).to_numpy()[d.unit]
    d["date"] = pd.to_datetime(d.date)
    c = c[c.unit >= 0].copy()
    c["sect"] = u.maint_sect.astype(str).to_numpy()[c.unit]
    return u, d, c


def batch_days(d):
    """Section-days with far more pickups than that section's usual weekday in that month (Poisson 99.9%)."""
    day = d.groupby(["sect", "date"]).Quantity.sum().rename("n").reset_index()
    day["ym"] = day.date.dt.to_period("M")
    wd = day.groupby(["sect", "ym"]).n.transform("sum") / 21.7  # weekdays per month
    day["batch"] = (day.n >= 5) & (day.n > stats.poisson.ppf(0.999, wd.clip(lower=0.2)))
    return day


def care(d, day):
    d = d.merge(day[["sect", "date", "batch"]], on=["sect", "date"], how="left")
    mp = pd.to_numeric(d.Milepost, errors="coerce")
    d = d.assign(unknown_sex=d["Animal Gender"].fillna("4. Unknown").str.startswith("4"),
                 whole_mp=(mp == mp.round()), comment=d.COMMENT_STR.notna())
    return d.groupby(["sect", "year"])[["unknown_sex", "whole_mp", "comment", "batch"]].mean()


def breaks(d, c, alpha=0.05):
    """One change point per section in p = carcasses / (carcasses + crashes)."""
    yrs = np.array(YEARS)
    cy = d[d.year.isin(YEARS)].groupby(["sect", "year"]).Quantity.sum().unstack(fill_value=0).reindex(columns=YEARS, fill_value=0)
    ky = c[c.year.isin(YEARS)].groupby(["sect", "year"]).size().unstack(fill_value=0).reindex(columns=YEARS, fill_value=0)
    sects = cy.index.intersection(ky.index)
    rows = []
    for s in sects:
        x, k = cy.loc[s].to_numpy(float), ky.loc[s].to_numpy(float)
        n = x + k
        if n.sum() < 200 or k.sum() < 30:
            continue
        ll = lambda xx, nn: (xx * np.log(np.clip(xx.sum() / nn.sum(), 1e-9, 1)) +
                             (nn - xx) * np.log(np.clip(1 - xx.sum() / nn.sum(), 1e-9, 1))).sum()
        l0 = ll(x, n)
        best = max(range(2, len(yrs) - 1), key=lambda j: ll(x[:j], n[:j]) + ll(x[j:], n[j:]))
        l1 = ll(x[:best], n[:best]) + ll(x[best:], n[best:])
        # quasi-binomial: scale by the two-segment model's Pearson dispersion
        p_fit = np.r_[np.full(best, x[:best].sum() / n[:best].sum()), np.full(len(yrs) - best, x[best:].sum() / n[best:].sum())]
        disp = max(1.0, (((x - n * p_fit) ** 2) / np.clip(n * p_fit * (1 - p_fit), 1e-9, None)).sum() / (len(yrs) - 3))
        lr = 2 * (l1 - l0) / disp
        p = min(1.0, stats.chi2.sf(lr, 1) * (len(yrs) - 3))  # Bonferroni over split years
        before, after = x[:best].sum() / k[:best].sum(), x[best:].sum() / k[best:].sum()
        rows.append({"sect": s, "break_year": int(yrs[best]), "carc_per_crash_before": before, "after": after,
                     "fold": after / before if before > 0 else np.inf, "p": p, "carcasses": int(x.sum()), "crashes": int(k.sum())})
    b = pd.DataFrame(rows)
    b["flag"] = fdrcorrection(b.p, alpha)[0] & (np.abs(np.log(b.fold.replace(0, 1e-3))) >= np.log(2))
    return b


def care_change(cs, b):
    """Did the care score move at the same year? (after minus before, percentage points)."""
    out = []
    for r in b.itertuples():
        g = cs.loc[r.sect] if r.sect in cs.index.get_level_values(0) else None
        if g is None:
            out.append({}); continue
        pre, post = g[g.index < r.break_year].mean(), g[g.index >= r.break_year].mean()
        out.append(((post - pre) * 100).round(1).to_dict())
    return pd.DataFrame(out, index=b.index)


def rut(d):
    g = d["Animal Gender"].fillna("")
    adult = g.str.startswith("1") | g.str.startswith("2")
    m = d[adult].assign(male=g[adult].str.startswith("1"), month=d.date.dt.month)
    out = {}
    for sp in ("all", "whitetail", "mule"):
        x = m if sp == "all" else m[m.species == sp]
        s = x.groupby("month").apply(lambda t: np.average(t.male, weights=t.Quantity), include_groups=False)
        out[sp] = s.round(3).tolist()
    return out


def die_off(u, d):
    hd = gpd.read_file(ROOT / "data" / "fwp_deer.gpkg", layer="hunting_districts")
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(u.x, u.y), crs=6514).to_crs(hd.crs)
    j = gpd.sjoin(pts, hd[["REG", "geometry"]], how="left", predicate="within")
    reg = j[~j.index.duplicated()].REG.to_numpy()
    d = d.assign(reg=reg[d.unit])
    h = pd.read_csv(ROOT / "data" / "fwp_deer_harvest_2016_2025.csv")
    h.columns = h.columns.str.strip()
    h = h[h.Residency.eq("SUM") & h["Deer Species"].eq("all_deer")]
    h["district"] = h["Hunting District"].astype(str).str.strip()
    dreg = hd.assign(district=hd.DISTRICT.astype(str).str.strip()).drop_duplicates("district").set_index("district").REG
    h["reg"] = h.district.map(dreg)
    yrs = [y for y in range(2016, 2026) if y != 2017]
    cy = d[d.year.isin(yrs)].groupby(["reg", "year"]).Quantity.sum().unstack().reindex(columns=yrs)
    hy = h[h["License Year"].isin(yrs)].groupby(["reg", "License Year"])["Total Harvest"].sum().unstack().reindex(columns=yrs)
    # each relative to its own region mean, then year-to-year co-movement
    rc, rh = cy.div(cy.mean(1), axis=0), hy.div(hy.mean(1), axis=0)
    out = {}
    for r in rc.index.intersection(rh.index):
        a, b = np.log(rc.loc[r]), np.log(rh.loc[r])
        out[str(int(r)) if pd.notna(r) else "none"] = {
            "carcass_index": rc.loc[r].round(2).tolist(), "harvest_index": rh.loc[r].round(2).tolist(),
            "corr_log": round(float(np.corrcoef(a, b)[0, 1]), 2)}
    return {"years": yrs, "regions": out}


def salvage(u, d):
    yrs = [y for y in range(2016, 2026) if y != 2017]
    county = u.county.astype(str).str.upper().to_numpy()[d.unit]
    per_year = pd.Series(d.Quantity.to_numpy(), index=county).groupby(level=0).sum() / len(yrs)
    t = pd.DataFrame({"permits_first_year": SALVAGE_2014}).join(per_year.rename("carcasses_per_year"))
    t["permits_per_100_carcasses"] = (100 * t.permits_first_year / t.carcasses_per_year).round(1)
    return t.sort_values("permits_per_100_carcasses")


def persistence(u, d, keep_units):
    L = u.len.to_numpy()
    cnt = lambda yrs: np.bincount(d.unit[d.year.isin(yrs)], d.Quantity[d.year.isin(yrs)], minlength=len(u)).astype(float)
    a, b = cnt([2016, 2018, 2019, 2020, 2021]) / L, cnt([2022, 2023, 2024, 2025]) / L
    a[~keep_units], b[~keep_units] = -1, -1
    Lk = np.where(keep_units, L, 0)
    fa, fb = flag(a, Lk, 0.01) & keep_units, flag(b, Lk, 0.01) & keep_units
    return float((fa & fb).sum() / fa.sum())


def main():
    u, d, c = load()
    day = batch_days(d)
    cs = care(d, day)
    com = d.COMMENT_STR.dropna().astype(str).str.upper()
    kw = {k: int(com.str.contains(k, regex=False).sum()) for k in KEYWORDS}
    examples = {k: com[com.str.contains(k, regex=False)].value_counts().head(5).to_dict() for k in kw if kw[k]}
    b = breaks(d, c)
    b = pd.concat([b, care_change(cs, b)], axis=1)
    flagged = b[b.flag]
    sect = u.maint_sect.astype(str).to_numpy()
    in_flag = np.isin(sect, flagged.sect)

    # persistence without flagged sections, against dropping the same number of random sections
    pers_all = persistence(u, d, np.ones(len(u), bool))
    pers_drop = persistence(u, d, ~in_flag)
    rng = np.random.default_rng(0)
    pool = b.sect.to_numpy()
    rand = [persistence(u, d, ~np.isin(sect, rng.choice(pool, len(flagged), replace=False))) for _ in range(50)]

    # winter-heavy stretches: are they piled up in flagged sections?
    import seasonal_swing as S
    SW = S.load()
    lab, _ = S.regimes(SW, 3)
    sig = S.swing_test(SW).sig.to_numpy()
    from scipy.spatial import cKDTree
    _, near = cKDTree(np.c_[u.x, u.y]).query(SW["mid"])
    lix_flag = in_flag[near]
    mi = SW["lix"].geometry.length.to_numpy() / 1609.344
    winter = sig & (lab == 0)

    res = {
        "batch_days": {"share_of_carcasses_on_batch_days": float(day.loc[day.batch, "n"].sum() / day.n.sum()),
                       "batch_days": int(day.batch.sum()),
                       "batch_share_by_month": day.assign(m=day.date.dt.month).groupby("m").apply(
                           lambda t: t.loc[t.batch, "n"].sum() / t.n.sum(), include_groups=False).round(3).tolist()},
        "care_statewide_by_year": cs.groupby(level=1).mean().round(3).to_dict(),
        "comment_keywords": kw, "comment_examples": examples,
        "sections_tested": int(len(b)), "sections_flagged": int(len(flagged)),
        "flagged": flagged.round(3).to_dict("records"),
        "flagged_share": {"miles": float(u.len[in_flag].sum() / u.len.sum()),
                          "carcasses": float(d.Quantity[in_flag[d.unit]].sum() / d.Quantity.sum())},
        "rut_buck_share_by_month": rut(d),
        "die_off": die_off(u, d),
        "salvage": salvage(u, d).reset_index(names="county").to_dict("records"),
        "reruns": {
            "persistence_top1_all": pers_all, "persistence_without_flagged": pers_drop,
            "persistence_without_random_sections_q05_q50_q95": np.percentile(rand, [5, 50, 95]).round(3).tolist(),
            "winter_heavy_miles_in_flagged_sections": float(mi[winter & lix_flag].sum() / mi[winter].sum()),
            "all_profiled_miles_in_flagged_sections": float(mi[(SW["D"].sum(1) >= S.MIN_DEER_K) & lix_flag].sum()
                                                            / mi[SW["D"].sum(1) >= S.MIN_DEER_K].sum()),
        },
    }
    flagged[["sect", "break_year", "carc_per_crash_before", "after", "fold", "p", "carcasses", "crashes"]].round(3).to_csv(
        A / "mdt_flag_list.csv", index=False)
    (A / "recording_probe.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    # a planted break must be found, a flat section must not
    rng = np.random.default_rng(3)
    k = rng.poisson(40, (2, 8))
    x = np.vstack([rng.binomial(k[0] * 3, 0.6), np.r_[rng.binomial(k[1, :4] * 3, 0.6), rng.binomial(k[1, 4:] * 3, 0.15)]])
    rows = [{"sect": s, "year": y, "Quantity": int(x[i, j])} for i, s in enumerate("ab") for j, y in enumerate(YEARS)]
    dd = pd.DataFrame(rows)
    cc = pd.DataFrame([{"sect": s, "year": y} for i, s in enumerate("ab") for j, y in enumerate(YEARS) for _ in range(k[i, j])])
    bb = breaks(dd, cc).set_index("sect")
    assert bb.loc["b", "flag"] and not bb.loc["a", "flag"], bb
    main()
