"""Seasonal and annual vehicle exposure (MVMT, 2016-2025) per MDT traffic segment.

Output: data/exposure.gpkg. mvmt_year spans the calendar; mvmt_<season> adds LAG_DAYS
per year so exposure matches the carcass lag window. *_no2017 omits 2017.
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from carcass_seasons import LAG_DAYS, SEASON

DATA = Path(__file__).parent / "data"
YEARS = range(2016, 2026)
# ponytail: site counts can jump 20x when a counter moves or on tiny roads; cap the
# change relative to 2025. Vary this in sensitivity checks.
RATIO_CAP = 2.5


def yearly_aadt(seg, sites):
    """Segment 2025 AADT scaled by its count site's year/2025 ratio."""
    cols = [f"AADT_{y % 100}" for y in YEARS]
    h = sites.set_index("SITE_ID")[cols].apply(pd.to_numeric, errors="coerce")
    h = h.where(h > 0).reindex(seg.SITE_ID)
    h.columns = list(YEARS)
    ratio = h.div(h[2025], axis=0).interpolate(axis=1, limit_area="inside")
    ratio = ratio.set_axis(seg.index).clip(1 / RATIO_CAP, RATIO_CAP)
    observed = ratio.notna().mean(axis=1)
    by_group = ratio.groupby(seg.FACTOR_GRP).transform("median")
    ratio = ratio.fillna(by_group).fillna(ratio.median())
    return ratio.mul(seg.aadt, axis=0), observed


def season_days(year):
    d = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    return d.month.value_counts()


def season_mult(factors):
    """factor_grp x month multipliers, rescaled so each group's annual mean is 1."""
    m = factors.pivot(index="factor_grp", columns="month", values="multiplier")
    w = season_days(2025).reindex(m.columns)
    return m.div((m * w).sum(axis=1) / w.sum(), axis=0)


def build(seg, sites, factors):
    aadt, observed = yearly_aadt(seg, sites)
    mult = season_mult(factors).reindex(seg.FACTOR_GRP).set_axis(seg.index)
    out = seg.copy()
    out["aadt_history_observed"] = observed
    for y in YEARS:
        out[f"aadt_{y}"] = aadt[y]
    for suffix, years in {"": list(YEARS), "_no2017": [y for y in YEARS if y != 2017]}.items():
        total = {y: aadt[y] * out.SEC_LNT_MI / 1e6 for y in years}  # million mi/day
        out[f"mvmt_year{suffix}"] = sum(total[y] * season_days(y).sum() for y in years)
        for s in dict.fromkeys(SEASON.values()):
            months = [m for m, v in SEASON.items() if v == s]
            acc = 0
            for y in years:
                days = season_days(y).reindex(months)
                daily = (mult[months] * days).sum(axis=1) / days.sum()
                acc = acc + total[y] * daily * (days.sum() + LAG_DAYS)
            out[f"mvmt_{s.lower()}{suffix}"] = acc
    return out


if __name__ == "__main__":
    seg = gpd.read_file(DATA / "mdt_traffic.gpkg", layer="segments")
    sites = gpd.read_file(DATA / "mdt_traffic.gpkg", layer="count_sites", ignore_geometry=True)
    for c in ("SEC_LNT_MI", "CORR_MIOFF", "CORR_ENDMI"):
        seg[c] = pd.to_numeric(seg[c])
    seg["aadt"] = pd.to_numeric(seg.TYC_AADT, errors="coerce")
    bad = ~(seg.aadt > 0)
    print(f"dropping {bad.sum()} segments without AADT ({seg.SEC_LNT_MI[bad].sum():.1f} mi)")
    seg = seg[bad.eq(False)].reset_index(drop=True)
    seg["one_way"] = seg.ONE_WAY.eq("Yes")
    keep = ["CORRIDOR", "CORR_MIOFF", "CORR_ENDMI", "SEC_LNT_MI", "SITE_ID", "FACTOR_GRP",
            "CNTY_NM", "one_way", "aadt", "geometry"]
    out = build(seg[keep], sites, pd.read_csv(DATA / "monthly_traffic_factors.csv"))

    mv = [c for c in out if c.startswith("mvmt_")]
    assert out[mv].notna().all().all() and (out[mv] > 0).all().all()
    lagged = out[[f"mvmt_{s}" for s in ("winter", "spring", "summer", "fall")]].sum(axis=1)
    # seasons exceed the year only by the 8 lag days (~2.2%)
    assert np.allclose(lagged / out.mvmt_year, 1 + 4 * LAG_DAYS / 365.25, atol=0.01)
    out.to_file(DATA / "exposure.gpkg", layer="exposure", driver="GPKG")
    print(out[mv].sum().round(0).to_string())
