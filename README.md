# Where and when Montana drivers hit deer

Interactive map of deer picked up along Montana's state highways, 2016–2025 (2017 left out because much of its spring and summer pickup was never recorded): https://benoliver.dev/deer/

The data files (`deer.pmtiles`, `data.json`) are built by `build_web.py` in the graduate project from Montana Department of Transportation carcass records, traffic counts and speed limits; Montana Highway Patrol stops (Stanford Open Policing Project); and U.S. Census places. A personal graduate research project by Ben Oliver; not peer reviewed.

Methods, validation checks and the frozen 2026 forecast: https://benoliver.dev/deer/methods/ (`methods/`).

## Run locally

The map tiles load in pieces (HTTP range requests), so serve the folder rather than opening `index.html` as a file:

```bash
npx http-server . -p 8137
```

## License

Map and data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Free to reuse with credit to Ben Oliver.
Basemap: [OpenFreeMap](https://openfreemap.org/), with data © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors (ODbL).
Bundled libraries in `vendor/`: MapLibre GL JS 5.24.1 and PMTiles 4.5.0, both BSD-3-Clause (license files included).
Route shields (`shields*.png`): U.S. highway sign designs from [Wikimedia Commons](https://commons.wikimedia.org/), public domain.
Fonts in `fonts/`: Overpass, Overpass Mono and Source Serif 4 (Latin subsets), SIL Open Font License 1.1 (license files included).
