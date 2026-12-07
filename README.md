# Where and when Montana drivers hit deer

[![Site](https://img.shields.io/badge/site-benoliver.dev%2Fdeer-2d6a4f)](https://benoliver.dev/deer/)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![Map and data: CC BY 4.0](https://img.shields.io/badge/map%20%26%20data-CC%20BY%204.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)

An interactive map of deer picked up along Montana's state highways, 2016–2025, with the rate per mile driven, when in the year each stretch is worst, and a methods page that checks how much of it holds up: https://benoliver.dev/deer/

![The map](docs/hero.webp)

The map uses Montana Department of Transportation carcass records, traffic counts and speed limits; Montana Highway Patrol stops (Stanford Open Policing Project); FWP hunting and range layers; and U.S. Census places and blocks. It's a personal graduate research project by Ben Oliver and hasn't been peer reviewed. Methods and validation checks: https://benoliver.dev/deer/methods/

## Layout

```text
docs/       the website (GitHub Pages serves this folder): map, methods page, tiles, data.json
src/deer/   shared code: carcasses, exposure, lixels and kernels, seasonal swing, zones, 1-mile units
scripts/    data pulls from MDT, FWP, EarthEnv and Stanford; traffic factor parsing; shield icons
analysis/   01_network  02_backtest  03_recording  04_people_and_deer  05_hunting
site/       builders that only draw: map tiles and data.json, methods figures, shields, screenshots
data/       raw and derived data, not committed; data/README.md links every source
```

## Reproduce

Everything runs with [uv](https://docs.astral.sh/uv/). You'll also need GDAL's `ogr2ogr` (for the map tiles) and Poppler's `pdftotext` (for the traffic factor PDF) on your path.

```bash
uv sync
```

Put the hand-downloaded files in place (see [data/README.md](data/README.md)), then:

```bash
make data       # pull everything that has an API
make network    # exposure, 160 m lixels and kernel rates, the town-street network, 1-mile units
make checks     # every number on the methods page, into data/audit/
make site       # methods figures, docs/deer.pmtiles and docs/data.json, shields
```

Which step makes what:

| Step | Makes |
|---|---|
| `analysis/02_backtest/backtest_web.py` | Figures 1, 2, 6, 7; the backtest numbers; stretch halves for the map popups (~2 min) |
| `analysis/02_backtest/exposure_error.py` | Figure 3 (~1 min) |
| `analysis/03_recording/timing_check.py` | Figure 4 |
| `analysis/03_recording/recording_probe.py` | Figures 4, 10, 11 and the recording-practice section |
| `analysis/04_people_and_deer/population_test.py` | Figure 8 (~3 min) |
| `analysis/05_hunting/hunting.py` | Hunting rules and deer range section (~2 min) |
| `site/methods_figures.py` | Every methods figure, both themes, into `docs/methods/fig/` (the season groups are cached on first run) |
| `site/build_web.py` | `docs/deer.pmtiles` and `docs/data.json` (~2 min) |

The header pictures and the link preview card are screenshots of the running page: serve it with `npx http-server docs -p 8137`, then `make screenshots`. The preview card's source, `docs/og.html`, is kept locally and isn't published.

To look at the site locally, serve `docs/` the same way (the map tiles load in pieces with HTTP range requests, so opening `index.html` as a file won't work).

## License

Code: [MIT](LICENSE). Map, figures, text and data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), free to reuse with credit to Ben Oliver ([CITATION.cff](CITATION.cff) has the details).
Basemap: [OpenFreeMap](https://openfreemap.org/), with data © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors (ODbL).
Bundled libraries in `docs/vendor/`: MapLibre GL JS 5.24.1 and PMTiles 4.5.0, both BSD-3-Clause (license files included).
Route shields (`docs/shields*.png`): U.S. highway sign designs from [Wikimedia Commons](https://commons.wikimedia.org/), public domain.
Fonts in `docs/fonts/`: Overpass, Overpass Mono and Source Serif 4 (Latin subsets), SIL Open Font License 1.1 (license files included).
