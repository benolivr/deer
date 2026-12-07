# Data

Nothing in this folder is committed except this file (about 1.2 GB once everything is in place). Most of it is pulled by script, straight from the source; a few files have to be downloaded by hand to the path given.

| Data | Source | How to get it |
|---|---|---|
| Deer carcass pickups, 2016-2025 | [Montana Department of Transportation](https://www.mdt.mt.gov/publications/datastats/crashdata.aspx) | Download to `project1/CarcassData2016-2025.xlsx` |
| Traffic segments and count-site AADT histories | [MDT Traffic MapServer](https://gis.mtmdt.us/server/rest/services/MDTGIS/Traffic/MapServer) | `scripts/fetch_mdt_traffic.py` |
| Monthly traffic adjustment factors, 2025 | [MDT traffic data publications](https://www.mdt.mt.gov/publications/datastats/) | Download the 2025 Adjustment Factors PDF to `adjustment_factors/Adjust-Factors-2025.pdf`, then `scripts/parse_adjustment_factors.py` |
| Route attributes (signed route, county, maintenance section) | [MDT Routes MapServer](https://gis.mtmdt.us/server/rest/services/MDTGIS/Routes/MapServer) | Pulled on first use into `mdt_route_attributes.csv` |
| Reported animal crashes | [MDT Public Crash Information (Animals)](https://gis.mtmdt.us/server/rest/services/MDTGIS/Public_Crash_Information_Animals/MapServer) | `scripts/fetch_animal_crashes.py` |
| Posted speed limits | [MDT ALTIS route events](https://gis.mtmdt.us/server/rest/services/ALTIS/ALTIS_Route_Events/MapServer) | `scripts/fetch_speed_limits.py` |
| Terrain Ruggedness Index, 1 km | [EarthEnv](https://www.earthenv.org/topography) (Amatulli et al. 2018) | `scripts/fetch_terrain.py` |
| Montana Highway Patrol stops, 2009-2017 | [Stanford Open Policing Project](https://openpolicing.stanford.edu/data/) | `scripts/fetch_mhp_stops.py` |
| Winter range, restricted hunting areas, CWD zones, hunting districts, city limits | [Montana Fish, Wildlife & Parks GIS](https://gis-mtfwp.hub.arcgis.com/) | `scripts/fetch_fwp.py` |
| Town names and boundaries | [U.S. Census TIGER/Line 2024 places](https://www2.census.gov/geo/tiger/TIGER2024/PLACE/tl_2024_30_place.zip) | Download to `tl_2024_30_place.zip` |
| Deer harvest by hunting district, 2016-2025 | [FWP harvest reports](https://myfwp.mt.gov/fwpPub/harvestReports) | Export to `fwp_deer_harvest_2016_2025.csv` |
| 2020 census blocks | [U.S. Census TIGER/Line 2020](https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/tl_2020_30_tabblock20.zip) | Download to `census/` |
| State boundary and border | [Montana State Library, MSDI](https://msl.mt.gov/geoinfo/) | Download to `project1/` (`MontanaStateBoundary.zip`, `MT-border.gdb`) |
| Project 1 lixels (distance to water) | [montana-deer-collisions](https://github.com/benolivr/montana-deer-collisions) | Build with that repo's scripts; save as `project1/MT_wvc_lixels_master_99.gpkg` (only `src/deer/units.py` uses it) |
| Highway shield icons | Wikimedia Commons | `scripts/fetch_shields.sh` (into `site/shields_svg/`) |
| Roadkill salvage permits, first year | [Flathead Beacon](https://flatheadbeacon.com/2014/11/24/860-roadkill-salvage-permits-issued-first-year-law/) | Typed into `analysis/03_recording/recording_probe.py` |

Everything else here is made by the pipeline: `exposure.gpkg`, `rate_lixels.gpkg`, `seasonal_swing.pkl` (the monthly cache, built on first use), and the small outputs in `audit/` that the methods page reads.
