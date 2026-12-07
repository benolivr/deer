# Where and when Montana drivers hit deer

Interactive map of deer picked up along Montana's state highways, 2016–2025 (2017 left out because much of its spring and summer pickup was never recorded): https://benoliver.dev/deer/

The data files (`deer.pmtiles`, `data.json`) are built by `build_web.py` in the graduate project from Montana Department of Transportation carcass records, traffic counts and speed limits; Montana Highway Patrol stops (Stanford Open Policing Project); and U.S. Census places. A personal graduate research project by Ben Oliver; not peer reviewed.

Methods and validation checks: https://benoliver.dev/deer/methods/ (`methods/`). The code behind every number is in `analysis/`.

## Run locally

The map tiles load in pieces (HTTP range requests), so serve the folder rather than opening `index.html` as a file:

```bash
npx http-server . -p 8137
```

## Repository layout

The repo root is the site itself (GitHub Pages serves it as-is). `analysis/` holds every script needed to rebuild what the site shows, and nothing else: the data pulls, the map tiles and `data.json`, the methods page figures, and the checks behind each number. My course notebook and the Project 1 code live elsewhere; only the few Project 1 files the site uses are listed below.

## Reproduce the analysis

Everything in `analysis/` runs with [uv](https://docs.astral.sh/uv/). You'll also need GDAL's `ogr2ogr` (for the map tiles) and Poppler's `pdftotext` (for the traffic factor PDF) on your path.

```bash
cd analysis
uv sync
```

### Data

Most of the data is pulled by script, straight from the source. A few files have to be downloaded by hand into `analysis/data/` (which is git-ignored), as listed.

| Data | Source | How to get it |
|---|---|---|
| Deer carcass pickups, 2016-2025 | [Montana Department of Transportation](https://www.mdt.mt.gov/publications/datastats/crashdata.aspx) | Download to `data/project1/CarcassData2016-2025.xlsx` |
| Traffic segments and count-site AADT histories | [MDT Traffic MapServer](https://gis.mtmdt.us/server/rest/services/MDTGIS/Traffic/MapServer) | `fetch_mdt_traffic.py` |
| Monthly traffic adjustment factors, 2025 | [MDT traffic data publications](https://www.mdt.mt.gov/publications/datastats/) | Download the 2025 Adjustment Factors PDF to `data/adjustment_factors/Adjust-Factors-2025.pdf`, then `parse_adjustment_factors.py` |
| Reported animal crashes | [MDT Public Crash Information (Animals)](https://gis.mtmdt.us/server/rest/services/MDTGIS/Public_Crash_Information_Animals/MapServer) | `fetch_animal_crashes.py` |
| Posted speed limits | [MDT ALTIS route events](https://gis.mtmdt.us/server/rest/services/ALTIS/ALTIS_Route_Events/MapServer) | `fetch_speed_limits.py` |
| Terrain Ruggedness Index, 1 km | [EarthEnv](https://www.earthenv.org/topography) (Amatulli et al. 2018) | `fetch_terrain.py` |
| Montana Highway Patrol stops, 2009-2017 | [Stanford Open Policing Project](https://openpolicing.stanford.edu/data/) | `fetch_mhp_stops.py` |
| Winter range, restricted hunting areas, CWD zones, hunting districts; city limits | [Montana Fish, Wildlife & Parks GIS](https://gis-mtfwp.hub.arcgis.com/); [U.S. Census TIGER/Line 2024 places](https://www2.census.gov/geo/tiger/TIGER2024/PLACE/tl_2024_30_place.zip) | `fetch_fwp.py` |
| Deer harvest by hunting district, 2016-2025 | [FWP harvest reports](https://myfwp.mt.gov/fwpPub/harvestReports) | Export to `data/fwp_deer_harvest_2016_2025.csv` |
| 2020 census blocks | [U.S. Census TIGER/Line 2020](https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/tl_2020_30_tabblock20.zip) | Download to `data/census/` |
| State boundary and border | [Montana State Library, MSDI](https://msl.mt.gov/geoinfo/) | Download to `data/project1/` (`MontanaStateBoundary.zip`, `MT-border.gdb`) |
| Project 1 lixels (distance to water) | [montana-deer-collisions](https://github.com/benolivr/montana-deer-collisions) | Build with that repo's scripts; save as `data/project1/MT_wvc_lixels_master_99.gpkg` (only `audit/units.py` uses it) |
| Highway shield icons | Wikimedia Commons | `fetch_shields.sh` |
| Roadkill salvage permits, first year | [Flathead Beacon](https://flatheadbeacon.com/2014/11/24/860-roadkill-salvage-permits-issued-first-year-law/) | Typed into `audit/recording_probe.py` |

### Run order

From `analysis/`:

```bash
uv run python fetch_mdt_traffic.py
uv run python fetch_animal_crashes.py
uv run python fetch_speed_limits.py
uv run python fetch_terrain.py
uv run python fetch_mhp_stops.py
uv run python fetch_fwp.py
uv run python parse_adjustment_factors.py
uv run python build_exposure.py
uv run python build_rate_lixels.py               # lixels and kernels; the monthly cache builds on first use
uv run python audit/units.py                     # 1-mile units for the checks
uv run python audit/backtest_web.py              # Figures 1, 2, 6, 7; ~2 min
uv run python audit/exposure_error.py            # Figure 3; ~1 min
uv run python audit/timing_check.py              # Figure 4
uv run python -W ignore audit/population_test.py # Figure 8; ~3 min
uv run python -W ignore audit/recording_probe.py # Figures 4, 10, 11
uv run python audit/hunting.py                   # hunting rules and deer range
uv run python audit/methods_figures.py           # every methods figure, both themes, into ../methods/fig/
uv run python build_web.py                       # ../deer.pmtiles and ../data.json
bash fetch_shields.sh && uv run python build_shields.py   # ../shields*.png and .json
```

The header pictures and the link preview card are screenshots of the running page: serve the repo root (`npx http-server .. -p 8137`), then run `uv run --with playwright python capture_hero.py` and `capture_og.py`. The preview card's source, `og.html`, is kept locally and isn't published.

## License

Map and data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Free to reuse with credit to Ben Oliver.
Basemap: [OpenFreeMap](https://openfreemap.org/), with data © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors (ODbL).
Bundled libraries in `vendor/`: MapLibre GL JS 5.24.1 and PMTiles 4.5.0, both BSD-3-Clause (license files included).
Route shields (`shields*.png`): U.S. highway sign designs from [Wikimedia Commons](https://commons.wikimedia.org/), public domain.
Fonts in `fonts/`: Overpass, Overpass Mono and Source Serif 4 (Latin subsets), SIL Open Font License 1.1 (license files included).
