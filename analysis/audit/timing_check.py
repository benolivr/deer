"""Is "November is worst" a deer fact or a pickup-schedule fact?

Carcass dates are collection dates (99% weekdays), set by crew schedules and snow cover.
Reported animal crashes carry the month the crash happened, recorded by police: a second
clock. Both are put on the same state-maintained 1-mile units, same years (2016, 2018-2024),
and divided by the same monthly traffic.

Writes data/audit/timing_check.json.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
import seasonal_swing as S  # noqa: E402

A = ROOT / "data" / "audit"
YEARS = [2016, 2018, 2019, 2020, 2021, 2022, 2023, 2024]


def month_index(month, weight=None):
    """Monthly count / monthly traffic, scaled so the average month (by traffic) is 1."""
    c = np.bincount(np.asarray(month) - 1, weight, minlength=12).astype(float)
    t = pd.read_pickle(S.CACHE)["mv_month"].sum(0)
    return (c / c.sum()) / (t / t.sum())


def main():
    o = pickle.load(open(A / "units_1mi.pkl", "rb"))
    d, c = o["deer"], o["crashes"]
    d = d[(d.unit >= 0) & d.year.isin(YEARS)]
    c = c[(c.unit >= 0) & c.year.isin(YEARS)]
    dates = pd.to_datetime(d.date)
    carc, crash = month_index(dates.dt.month, d.Quantity), month_index(c.CRASH_MONTH)
    # carcass months by year, to see how much the shape moves on its own
    by_year = np.array([month_index(dates.dt.month[d.year == y], d.Quantity[d.year == y]) for y in YEARS])
    lo, hi = by_year.min(0), by_year.max(0)
    out = {"years": YEARS, "carcasses": int(d.Quantity.sum()), "crashes": int(len(c)),
           "carcass_index": carc.round(2).tolist(), "crash_index": crash.round(2).tolist(),
           "carcass_year_range": [lo.round(2).tolist(), hi.round(2).tolist()],
           "peak_month": {"carcass": int(carc.argmax() + 1), "crash": int(crash.argmax() + 1)},
           "corr_log": float(np.corrcoef(np.log(carc), np.log(crash))[0, 1]),
           "weekday_share_carcass": float((dates.dt.dayofweek < 5).mean()),
           "carcass_per_crash_by_month": (np.bincount(dates.dt.month - 1, d.Quantity, minlength=12)
                                          / np.bincount(c.CRASH_MONTH - 1, minlength=12)).round(2).tolist()}
    (A / "timing_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    m = np.repeat(np.arange(1, 13), 10)
    assert month_index(m).std() > 0  # uneven traffic makes an even count uneven per mile driven
    main()
