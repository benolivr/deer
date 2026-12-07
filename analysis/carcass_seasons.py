"""Load deer carcasses and assign them to months/seasons with a backward-only lag.

A carcass collected on day D may have died on any of D-lag..D, so it belongs to every
group that window touches, at most once per group. "Month" and "season" pool all years.
"""
from pathlib import Path

import pandas as pd

XLSX = Path(__file__).parent / "data" / "project1" / "CarcassData2016-2025.xlsx"
LAG_DAYS = 2
SEASON = {m: s for s, ms in {"Winter": (12, 1, 2), "Spring": (3, 4, 5),
                             "Summer": (6, 7, 8), "Fall": (9, 10, 11)}.items() for m in ms}


def load_deer(path=XLSX):
    d = pd.read_excel(path)
    d = d[d["Animal Type"].astype(str).str.upper().str.contains("WHITETAIL DEER|MULE DEER")]
    d = d[~d["COMMENT_STR"].fillna("").astype(str).str.upper().str.contains("INVALID COORDINATE")]
    d = d.dropna(subset=["SMS_X_CORD", "SMS_Y_CORD"]).reset_index(names="source_row")
    # stored as UTC: 06:00/07:00 is local midnight, so this is a date, not a time of day
    d["date"] = (d["Carcass Collection Date"].dt.tz_localize("UTC")
                 .dt.tz_convert("America/Denver").dt.tz_localize(None).dt.normalize())
    return d


def add_groups(d, by="month", lag=LAG_DAYS):
    """Return d with a `group` column; boundary carcasses appear once in each group."""
    if by not in ("month", "season"):
        raise ValueError("by must be 'month' or 'season'")
    parts = []
    for k in range(lag + 1):
        m = (d["date"] - pd.Timedelta(days=k)).dt.month
        parts.append(d.assign(group=m if by == "month" else m.map(SEASON)))
    return pd.concat(parts).drop_duplicates(["source_row", "group"]).reset_index(drop=True)


if __name__ == "__main__":
    t = pd.DataFrame({"date": pd.to_datetime(["2024-03-01", "2024-03-03", "2024-02-29", "2024-01-02"])})
    t["source_row"] = range(4)
    g = lambda by: add_groups(t, by).groupby("source_row")["group"].agg(set).tolist()
    assert g("month") == [{2, 3}, {3}, {2}, {1, 12}]
    assert g("season") == [{"Winter", "Spring"}, {"Spring"}, {"Winter"}, {"Winter"}]
    assert not add_groups(t).duplicated(["source_row", "group"]).any()
    print("ok")
