"""Freeze the page's worst-1% stretches as a forecast for 2026, before any 2026 data exists.

Writes data/audit/forecast_2026.csv and data/audit/forecast_2026.json (the scoring rule,
the expected ranges and the CSV's SHA-256). Run once; rerunning after 2026 data is out
defeats the point, so it refuses to overwrite.

Expected ranges come from the backtest: the 2016-2021 list scored on each of 2022-2025.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
import seasonal_swing as S  # noqa: E402
from backtest_web import TEST, yearly_mvmt  # noqa: E402

OUT = ROOT / "data" / "audit"


def main():
    csv = OUT / "forecast_2026.csv"
    if csv.exists() and "--force" not in sys.argv:
        sys.exit(f"{csv} exists: the forecast is frozen")
    OUT.mkdir(exist_ok=True)
    pop = json.loads((ROOT / "web" / "data.json").read_text())["stretches"]
    rows = [{"stretch_id": int(i), "route": r[0], "county": r[1], "near": r[2], "lon": r[10], "lat": r[11],
             "list": lst} for i, r in pop.items() for lst, c in (("most_deer", r[7]), ("riskiest_per_mile_driven", r[8]))
            if c == 5]
    f = pd.DataFrame(rows).sort_values(["list", "stretch_id"])

    # expected ranges: the 2016-2021 lists scored year by year on 2022-2025
    SW = S.load()
    lix, deer = SW["lix"], SW["deer"]
    h = pd.read_pickle(ROOT / "data" / "audit" / "stretch_halves.pkl")
    sid = h["sid"]
    M, yrs = yearly_mvmt(lix)
    mi = lix.geometry.length.to_numpy() / 1609.344
    on_cc, on_rc = (h["train_cc"] == 5)[sid], (h["train_rc"] == 5)[sid]
    cap, lift = [], []
    for y in TEST:
        d = deer[deer.year == y]
        n = np.bincount(d.lixel, d.Quantity, minlength=len(lix))
        m = M[:, yrs.index(y)]
        cap.append(n[on_cc].sum() / n.sum())
        lift.append((n[on_rc].sum() / m[on_rc].sum()) / (n.sum() / m.sum()))
    f.to_csv(csv, index=False)
    sha = hashlib.sha256(csv.read_bytes()).hexdigest()
    rule = {
        "frozen": pd.Timestamp.now(tz="America/Denver").date().isoformat(),
        "sha256_forecast_2026_csv": sha,
        "stretches": {k: int(v) for k, v in f.list.value_counts().items()},
        "miles": {k: round(float(mi[((h["full_cc"] if k == "most_deer" else h["full_rc"]) == 5)[sid]].sum()), 1)
                  for k in ("most_deer", "riskiest_per_mile_driven")},
        "data": "MDT carcass records for calendar 2026, deer only, placed on state-maintained routes the same way as "
                "2016-2025 (build_rate_lixels.assign); exposure = 2026 AADT on the same lixels",
        "most_deer": {"measure": "share of 2026 deer picked up on the listed stretches",
                      "backtest_by_year_2022_2025": [round(float(x), 3) for x in cap],
                      "pass_if_at_least": round(float(min(cap)) * 0.8, 3)},
        "riskiest_per_mile_driven": {"measure": "2026 deer per MVMT on the listed stretches / statewide 2026 rate",
                                     "backtest_by_year_2022_2025": [round(float(x), 1) for x in lift],
                                     "pass_if_at_least": round(float(min(lift)) * 0.8, 1)},
        "pass_rule": "80% of the weakest backtest year, fixed before 2026 data exists",
    }
    (OUT / "forecast_2026.json").write_text(json.dumps(rule, indent=1))
    print(json.dumps(rule, indent=1))


if __name__ == "__main__":
    main()
