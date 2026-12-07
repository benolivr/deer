# Where and when Montana drivers hit deer

Interactive map of deer picked up along Montana's state highways, 2016–2025 (2017 left out because much of its spring and summer pickup was never recorded): https://benoliver.dev/deer/

The data files (`deer.pmtiles`, `data.json`) are built by `build_web.py` in the graduate project from Montana Department of Transportation carcass records, traffic counts and speed limits; Montana Highway Patrol stops (Stanford Open Policing Project); and U.S. Census places. A personal graduate research project by Ben Oliver; not peer reviewed.

Methods and validation checks: https://benoliver.dev/deer/methods/ (`methods/`). The code behind every number is in `analysis/`.

## Run locally

The map tiles load in pieces (HTTP range requests), so serve the folder rather than opening `index.html` as a file:

```bash
npx http-server . -p 8137
```

## Reproduce the analysis

Everything in `analysis/` runs with [uv](https://docs.astral.sh/uv/). You'll also need GDAL's `ogr2ogr` (for the map tiles) and Poppler's `pdftotext` (for the traffic factor PDF) on your path.

```bash
cd analysis
uv sync
```

### Data

Most of the data is pulled by script, straight from the source. A few files have to be downloaded by hand; put those in `analysis/data/` or `502_project1/` (next to `analysis/`) as listed.

| Data | Source | How to get it |
|---|---|---|
| Deer carcass pickups, 2016-2025 | [Montana Department of Transportation](https://www.mdt.mt.gov/publications/datastats/crashdata.aspx) | Download; save as `502_project1/CarcassData2016-2025.xlsx` |
| Traffic segments and count-site AADT histories | [MDT Traffic MapServer](https://gis.mtmdt.us/server/rest/services/MDTGIS/Traffic/MapServer) | `fetch_mdt_traffic.py` |
| Monthly traffic adjustment factors, 2025 | [MDT traffic data publications](https://www.mdt.mt.gov/publications/datastats/) | Download the 2025 Adjustment Factors PDF to `analysis/data/adjustment_factors/Adjust-Factors-2025.pdf`, then `parse_adjustment_factors.py` |
| Reported animal crashes | [MDT Public Crash Information (Animals)](https://gis.mtmdt.us/server/rest/services/MDTGIS/Public_Crash_Information_Animals/MapServer) | `fetch_animal_crashes.py` |
| Posted speed limits | [MDT ALTIS route events](https://gis.mtmdt.us/server/rest/services/ALTIS/ALTIS_Route_Events/MapServer) | `fetch_speed_limits.py` |
| Terrain Ruggedness Index, 1 km | [EarthEnv](https://www.earthenv.org/topography) (Amatulli et al. 2018) | `fetch_terrain.py` |
| Montana Highway Patrol stops, 2009-2017 | [Stanford Open Policing Project](https://openpolicing.stanford.edu/data/) | `fetch_mhp_stops.py` |
| Winter range, restricted hunting areas, CWD zones, hunting districts | [Montana Fish, Wildlife & Parks GIS](https://gis-mtfwp.hub.arcgis.com/) | `fetch_fwp.py` |
| Deer harvest by hunting district, 2016-2025 | [FWP harvest reports](https://myfwp.mt.gov/fwpPub/harvestReports) | Export to `analysis/data/fwp_deer_harvest_2016_2025.csv` |
| 2020 census blocks | [U.S. Census TIGER/Line 2020](https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/tl_2020_30_tabblock20.zip) | Download to `analysis/data/census/` |
| City limits (incorporated places) | [U.S. Census TIGER/Line 2024](https://www2.census.gov/geo/tiger/TIGER2024/PLACE/tl_2024_30_place.zip) | `fetch_fwp.py` |
| State boundary, county seats, state border | [Montana State Library, MSDI](https://msl.mt.gov/geoinfo/) | Download to `502_project1/` (`MontanaStateBoundary.zip`, `County_Largest_Towns_1992/`, `MT-border.gdb`) |
| Project 1 lixels (distance to water, old speed field) | [montana-deer-collisions](https://github.com/benolivr/montana-deer-collisions) | Build with that repo's scripts; save as `502_project1/MT_wvc_lixels_master_99.gpkg` (only `audit/units.py` uses it) |
| Roadkill salvage permits, first year | [Flathead Beacon](https://flatheadbeacon.com/2014/11/24/860-roadkill-salvage-permits-issued-first-year-law/) | Typed into `audit/recording_probe.py` |

### Run order

```bash
uv run python fetch_mdt_traffic.py
uv run python fetch_animal_crashes.py
uv run python fetch_speed_limits.py
uv run python fetch_terrain.py
uv run python fetch_mhp_stops.py
uv run python fetch_fwp.py
uv run python parse_adjustment_factors.py
uv run python build_exposure.py
uv run python build_rate_lixels.py
uv run jupyter nbconvert --to notebook --execute --inplace graduate_project_deer.ipynb   # views, seasonal groups, hunting zones; builds the seasonal cache on first run
uv run python audit/units.py                     # 1-mile units for the checks
uv run python audit/backtest_web.py              # Figures 1, 2, 6, 7; ~2 min
uv run python audit/exposure_error.py            # Figure 3; ~1 min
uv run python audit/timing_check.py              # Figure 4
uv run python -W ignore audit/population_test.py # Figure 8; ~3 min
uv run python -W ignore audit/recording_probe.py # Figures 4, 10, 11
uv run python audit/methods_figures.py           # draws every methods figure, both themes
uv run python build_web.py                       # map tiles and data.json for the site
```

`methods_figures.py` and `build_web.py` write into `analysis/web/`; copy those files over the site's own (`methods/fig/`, `deer.pmtiles`, `data.json`) to update the page.

`graduate_project_deer.ipynb` is my course notebook for this project, with the editing process, every figure and the printed numbers. The scripts do the work, and the notebook only imports them and draws.

## License

Map and data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Free to reuse with credit to Ben Oliver.
Basemap: [OpenFreeMap](https://openfreemap.org/), with data © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors (ODbL).
Bundled libraries in `vendor/`: MapLibre GL JS 5.24.1 and PMTiles 4.5.0, both BSD-3-Clause (license files included).
Route shields (`shields*.png`): U.S. highway sign designs from [Wikimedia Commons](https://commons.wikimedia.org/), public domain.
Fonts in `fonts/`: Overpass, Overpass Mono and Source Serif 4 (Latin subsets), SIL Open Font License 1.1 (license files included).
