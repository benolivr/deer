"""Download 1 km Terrain Ruggedness Index (EarthEnv, Amatulli et al. 2018) -> data/montana_tri_1km.tif.

TRI = mean absolute elevation difference (m) between a cell and its 8 neighbours, computed on
250 m GMTED2010 and averaged to 1 km. Clipped to the state border.
"""
from pathlib import Path

import geopandas as gpd
import rasterio
from rasterio.mask import mask

URL = "/vsicurl/https://data.earthenv.org/topography/tri_1KMmn_GMTEDmd.tif"
BORDER = Path(__file__).parent / "data" / "project1" / "MT-border.gdb"
OUT = Path(__file__).parent / "data" / "montana_tri_1km.tif"

if __name__ == "__main__":
    border = gpd.read_file(BORDER, layer="StateofMontana")
    with rasterio.open(URL) as src:  # reads only Montana's rows of the 468 MB global file
        shapes = border.to_crs(src.crs).geometry
        # all_touched keeps border cells so border roads still get a value
        arr, transform = mask(src, shapes, crop=True, all_touched=True)
        profile = {"driver": "GTiff", "dtype": arr.dtype, "count": 1, "crs": src.crs,
                   "nodata": src.nodata, "height": arr.shape[1], "width": arr.shape[2],
                   "transform": transform, "compress": "deflate"}
    with rasterio.open(OUT, "w", **profile) as dst:
        dst.write(arr)
    v = arr[arr != profile["nodata"]]
    print(arr.shape, f"valid {v.size:,}  min {v.min():.1f} median {sorted(v)[v.size // 2]:.1f} max {v.max():.1f}")
