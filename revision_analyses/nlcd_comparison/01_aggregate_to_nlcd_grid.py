"""Aggregate the 0.6-m greenspace map of one city to the 30-m NLCD grid.

For every 30-m NLCD pixel inside the city-core bounding box we count how many
0.5-m sub-pixels (60 x 60 = 3600 per NLCD pixel) belong to each of the eight
greenspace classes.  We also record what a coarser *categorical* map would keep
if each block of 1, 2, 5, 10 or 30 m were labelled by its dominant class.

Output: out/agg/<city>.npz
Usage: python 01_aggregate_to_nlcd_grid.py <city>   (e.g. Akron__OH)
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import sys, os, time, math, warnings
import numpy as np
import rasterio
import geopandas as gpd
from affine import Affine
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from rasterio.enums import Resampling

warnings.filterwarnings("ignore")

DATA = config.DATA
EXP = config.W15
NLCD_GRID = DATA + "NLCD2024-data/Annual_NLCD_LndCov_2024_CU_C1V1.tif"

CLASS_VALUES = [2, 4, 6, 8, 10, 12, 13, 14]      # 5 tree, 2 shrub, 1 grass
GROUP_OF = {2: 1, 4: 1, 6: 1, 8: 1, 10: 1, 12: 2, 13: 2, 14: 3}   # 1 tree 2 shrub 3 grass
SUB = 60                # 0.5-m sub-pixels per 30-m pixel
SCALES = [2, 4, 10, 20, 60]   # block sizes in sub-pixels: 1, 2, 5, 10, 30 m
CHUNK = int(os.environ.get("C15_CHUNK", 100))   # NLCD rows per chunk


def map_path(city):
    return config.map_path(city)


def block_sum(a, f):
    """Sum a 2-D array over f x f blocks."""
    h, w = a.shape
    return a.reshape(h // f, f, w // f, f).sum(axis=(1, 3))


def main(city):
    t0 = time.time()
    out = EXP + f"out/agg/{city}.npz"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        print("exists", out); return

    with rasterio.open(NLCD_GRID) as n:
        ncrs, nt = n.crs, n.transform
    bbox = gpd.read_file(DATA + f"Redlining_city_tile/{city}/{city}_bbox.shp")
    bb_ll = bbox.to_crs(4326).total_bounds
    minx, miny, maxx, maxy = bbox.to_crs(ncrs).total_bounds
    col0 = math.floor((minx - nt.c) / 30) - 2
    col1 = math.ceil((maxx - nt.c) / 30) + 2
    row0 = math.floor((nt.f - maxy) / 30) - 2
    row1 = math.ceil((nt.f - miny) / 30) + 2
    nr, nc = row1 - row0, col1 - col0
    x0, y0 = nt.c + col0 * 30, nt.f - row0 * 30
    fine = Affine(30 / SUB, 0, x0, 0, -30 / SUB, y0)

    lut_c = np.zeros(256, np.uint8)
    lut_g = np.zeros(256, np.uint8)
    for i, v in enumerate(CLASS_VALUES):
        lut_c[v] = i + 1
        lut_g[v] = GROUP_OF[v]

    cls = np.zeros((8, nr, nc), np.uint16)
    maj = np.zeros((len(SCALES), 3, nr, nc), np.uint16)     # dominant-class blocks
    vegmaj = np.zeros((len(SCALES), nr, nc), np.uint16)     # veg >= 50 % blocks

    with rasterio.open(map_path(city)) as src:
        with WarpedVRT(src, crs=ncrs, transform=fine, width=nc * SUB, height=nr * SUB,
                       resampling=Resampling.nearest) as vrt:
            for r in range(0, nr, CHUNK):
                n_rows = min(CHUNK, nr - r)
                a = vrt.read(1, window=Window(0, r * SUB, nc * SUB, n_rows * SUB))
                c = lut_c[a]
                for k in range(8):
                    cls[k, r:r + n_rows] = block_sum(c == k + 1, SUB)
                g = lut_g[a]
                del a, c
                # group counts on 1-m blocks, then build coarser blocks from them
                base = np.stack([block_sum(g == k, 2) for k in (1, 2, 3)]).astype(np.uint16)
                del g
                counts = {2: base}
                counts[4] = np.stack([block_sum(x, 2) for x in base])
                counts[10] = np.stack([block_sum(x, 5) for x in base])
                counts[20] = np.stack([block_sum(x, 2) for x in counts[10]])
                counts[60] = np.stack([block_sum(x, 3) for x in counts[20]])
                for si, s in enumerate(SCALES):
                    cnt = counts[s].astype(np.int32)
                    veg = cnt.sum(axis=0)
                    non = s * s - veg
                    allc = np.concatenate([non[None], cnt])        # non, tree, shrub, grass
                    win = allc.argmax(axis=0)                      # ties -> non-vegetation
                    f = SUB // s
                    for k in (1, 2, 3):
                        m = (win == k)
                        maj[si, k - 1, r:r + n_rows] = block_sum(m, f) if f > 1 else m
                    m = (veg * 2 >= s * s)
                    vegmaj[si, r:r + n_rows] = block_sum(m, f) if f > 1 else m
                print(f"  rows {r}-{r + n_rows} of {nr}  {time.time() - t0:.0f}s", flush=True)

    np.savez_compressed(
        out, cls=cls, maj=maj, vegmaj=vegmaj, row0=row0, col0=col0, nr=nr, nc=nc,
        x0=x0, y0=y0, class_values=np.array(CLASS_VALUES),
        scales_subpix=np.array(SCALES), sub=SUB, seconds=time.time() - t0)
    tot = cls.sum() / (nr * nc * SUB * SUB)
    print(f"{city}: grid {nr}x{nc}, vegetation share of window {tot:.3f}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
