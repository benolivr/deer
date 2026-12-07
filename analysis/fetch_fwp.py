"""Download Montana FWP deer layers to data/fwp_deer.gpkg (EPSG:6514).

Hunting districts (2026-27), deer population management units, and mapped general and
winter distribution for each species (not mapped on reservations or in national parks),
areas closed to hunting or weapon-restricted, CWD management hunt zones, and Census
incorporated places (city limits).
"""
from datetime import date
from pathlib import Path

import geopandas as gpd

from fetch_mdt_traffic import fetch

BASE = "https://services3.arcgis.com/Cdxz8r11hT0MGzg1/arcgis/rest/services"
OUT = Path(__file__).parent / "data" / "fwp_deer.gpkg"
LAYERS = {"hunting_districts": "ADMBND_HD_DEERELKLION", "deer_pmu": "WILD_DEER_MNGMTUNITS",
          "mule_distribution": "WILD_DISTRIB_MULEDEER", "whitetail_distribution": "WILD_DISTRIB_WTDEER",
          "restricted_areas": "ADMBND_HD_RESTRICTEDAREAS", "cwd_zones": "ADMBND_HD_CWD"}
# incorporated cities and towns: firearm discharge is banned inside most city limits
PLACES = "https://www2.census.gov/geo/tiger/TIGER2024/PLACE/tl_2024_30_place.zip"

if __name__ == "__main__":
    layers = {name: fetch(0, f"{BASE}/{svc}/FeatureServer") for name, svc in LAYERS.items()}
    pl = gpd.read_file(PLACES)
    # C1 = incorporated; drop the two consolidated city-counties, whose "city" is the whole county
    pl = pl[pl.CLASSFP.eq("C1") & ~pl.NAME.str.contains("County|Butte-Silver Bow")]
    layers["city_limits"] = pl.to_crs(6514)
    OUT.unlink(missing_ok=True)
    for name, g in layers.items():
        g["retrieved"] = date.today().isoformat()
        g.to_file(OUT, layer=name, driver="GPKG")
        print(f"{name}: {len(g):,} rows", g.get("USETYPE", g.iloc[:, 0]).value_counts().head(4).to_dict()
              if "USETYPE" in g else "")
