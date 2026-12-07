"""Parse MDT's 2025 factor PDF -> data/monthly_traffic_factors.csv (group, month, multiplier).

Published factor = AADT / traffic on that day-of-week in that month, so traffic relative
to AADT is 1/factor. `multiplier` is the mean of 1/factor over the seven weekdays:
average daily traffic in that month = AADT * multiplier. Axle factors are not used.
"""
import re
import subprocess
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
PDF = DATA / "adjustment_factors" / "Adjust-Factors-2025.pdf"
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def parse(text):
    out = {}
    for block in re.split(r"Axle Factors +Seasonal Factors", text)[1:]:
        block = re.split(r"Generated|Montana Department", block)[0]
        rows, label = [], []
        for line in block.splitlines():
            if line.strip().startswith("Group"):
                continue
            chunks = re.split(r" {2,}", line.strip())
            nums = [float(c) for c in chunks if re.fullmatch(r"\d+(\.\d+)?", c)]
            months = [c for c in chunks if c in MONTHS]
            # last text chunk is the seasonal (right) label; the left half can differ
            names = [c for c in chunks if re.fullmatch(r"[A-Z][A-Z0-9_ ]+", c)]
            label += names[-1:]
            if nums:  # a wrapped row can print a month with no numbers; skip it
                assert len(nums) == 14, (label, line)
                rows.append((months[0], nums[7:]))  # right half = seasonal
        assert [r[0] for r in rows] == MONTHS, (label, rows)
        vals = np.array([r[1] for r in rows])
        name = " ".join(label)
        if name in out:  # the PDF repeats some groups across axle groups
            assert np.array_equal(out[name], vals), f"conflicting tables for {name}"
        out[name] = vals
    return out


if __name__ == "__main__":
    text = subprocess.run(["pdftotext", "-layout", str(PDF), "-"], check=True,
                          capture_output=True, text=True).stdout
    tables = parse(text)
    df = pd.concat([pd.DataFrame({"factor_grp": g, "month": range(1, 13),
                                  "multiplier": (1 / v).mean(axis=1)})
                    for g, v in tables.items()], ignore_index=True)
    year = df.groupby("factor_grp").multiplier.apply(lambda s: np.average(s, weights=DAYS))
    seg = gpd.read_file(DATA / "mdt_traffic.gpkg", layer="segments", ignore_geometry=True)
    missing = seg.loc[~seg.FACTOR_GRP.isin(df.factor_grp), "FACTOR_GRP"].value_counts()
    print(df.pivot(index="factor_grp", columns="month", values="multiplier").round(2).to_string())
    print("\nannual mean (should be ~1):\n", year.round(3).to_string())
    print("\nsegment groups without factors:", missing.to_dict())
    df.to_csv(DATA / "monthly_traffic_factors.csv", index=False)
