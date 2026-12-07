# Rebuild everything the site shows. Raw data first: see data/README.md for the hand downloads.
PY = uv run python

.PHONY: all data network checks site screenshots

all: network checks site

data:
	$(PY) scripts/fetch_mdt_traffic.py
	$(PY) scripts/fetch_animal_crashes.py
	$(PY) scripts/fetch_speed_limits.py
	$(PY) scripts/fetch_terrain.py
	$(PY) scripts/fetch_mhp_stops.py
	$(PY) scripts/fetch_fwp.py
	$(PY) scripts/parse_adjustment_factors.py
	bash scripts/fetch_shields.sh

network:
	$(PY) analysis/01_network/exposure.py
	$(PY) analysis/01_network/rate_lixels.py
	$(PY) analysis/01_network/town_lixels.py
	$(PY) analysis/01_network/units.py

checks:
	$(PY) analysis/02_backtest/backtest_web.py
	$(PY) analysis/02_backtest/exposure_error.py
	$(PY) analysis/03_recording/timing_check.py
	$(PY) -W ignore analysis/03_recording/recording_probe.py
	$(PY) -W ignore analysis/04_people_and_deer/population_test.py
	$(PY) analysis/05_hunting/hunting.py

site:
	$(PY) site/methods_figures.py
	$(PY) site/build_web.py
	$(PY) site/build_shields.py

# needs the site served at localhost:8137 (npx http-server docs -p 8137)
screenshots:
	uv run --with playwright python site/capture_hero.py
	uv run --with playwright python site/capture_og.py
