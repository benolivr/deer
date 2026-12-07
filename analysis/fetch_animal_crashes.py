"""Download MDT reported animal crashes -> data/mdt_animal_crashes.gpkg (EPSG:6514)."""
from datetime import date
from pathlib import Path

from fetch_mdt_traffic import fetch

BASE = "https://gis.mtmdt.us/server/rest/services/MDTGIS/Public_Crash_Information_Animals/MapServer"
OUT = Path(__file__).parent / "data" / "mdt_animal_crashes.gpkg"

if __name__ == "__main__":
    g = fetch(0, BASE)
    g["retrieved"] = date.today().isoformat()
    OUT.unlink(missing_ok=True)
    g.to_file(OUT, layer="animal_crashes", driver="GPKG")
    print(f"{len(g):,} rows, {int(g.geometry.isna().sum())} without geometry")
