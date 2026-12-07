"""Numbers for the methods page's "Hunting rules and deer range" section.

Stratified rate ratios (road system x AADT quartile x speed band, route bootstrap) for each
FWP zone, and the winter vs summer inside/outside ratio for each species' winter range.
Writes data/audit/hunting.json.

    uv run python audit/hunting.py      # ~2 min
"""
import json
import sys
from pathlib import Path

import geopandas as gpd

sys.path.insert(0, str(Path(__file__).parents[1]))
import hunting_zones as H  # noqa: E402
import seasonal_swing as S  # noqa: E402

SW = S.load()
lix, T = SW["lix"], SW["T"]
master = gpd.read_file(S.DATA / "rate_lixels.gpkg", layer="lixels_master")
zf = H.flags(lix)
speed, _ = H.speed_limits(lix)
rr = H.rate_ratios(lix, master.deer.to_numpy(float), master.mvmt.to_numpy(), zf, n_boot=300, speed=speed)


def season_ratio(D, inside, months):
    """Rate inside winter range over rate outside, in the given months."""
    rate = lambda m: D[m][:, months].sum() / T[m][:, months].sum()
    return float(rate(inside) / rate(~inside))


seasons = {sp: {"winter": season_ratio(SW[col], zf[f"{sp}_winter_range"].to_numpy(), [11, 0, 1, 2]),
                "summer": season_ratio(SW[col], zf[f"{sp}_winter_range"].to_numpy(), [5, 6, 7])}
           for sp, col in (("mule", "D_mule"), ("whitetail", "D_white"))}
out = {"rate_ratios": rr.round(3).to_dict("records"), "winter_range_by_season": seasons}
(S.DATA / "audit" / "hunting.json").write_text(json.dumps(out, indent=1))
print(rr.round(2).to_string(index=False), seasons, sep="\n")
