"""Compare our map with the EPA EnviroAtlas 1-m Meter-scale Urban Land Cover (MULC).

MULC is an independent 1-m land-cover product (different team, different method, with
its own published accuracy assessment).  For one study city this script
  (1) cross-tabulates our map against MULC on a common 1-m grid (pixel-level agreement), and
  (2) counts MULC classes inside each 30-m NLCD pixel (for fractional-cover agreement).

Output: out/mulc/<city>__<community>.npz   Usage: python 04_enviroatlas_reference.py <city>
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import sys, os, glob, math, time, warnings
import numpy as np
import rasterio
import geopandas as gpd
from affine import Affine
from shapely.geometry import box
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from rasterio.enums import Resampling
from rasterio.features import rasterize

warnings.filterwarnings("ignore")
DATA = config.DATA
EXP = config.W15
NLCD_GRID = DATA + "NLCD2024-data/Annual_NLCD_LndCov_2024_CU_C1V1.tif"
MULC_CODES = [10, 20, 30, 40, 52, 70, 80, 82, 91, 92]
OUR_VALUES = [2, 4, 6, 8, 10, 12, 13, 14]
SUB = 30          # 1-m sub-pixels per 30-m pixel
CHUNK = 100


def map_path(city):
    return config.map_path(city)


def main(city):
    with rasterio.open(NLCD_GRID) as n:
        ncrs, nt = n.crs, n.transform
    bbox = gpd.read_file(DATA + f"Redlining_city_tile/{city}/{city}_bbox.shp").to_crs(ncrs)
    minx, miny, maxx, maxy = bbox.total_bounds
    col0 = math.floor((minx - nt.c) / 30) - 2
    col1 = math.ceil((maxx - nt.c) / 30) + 2
    row0 = math.floor((nt.f - maxy) / 30) - 2
    row1 = math.ceil((nt.f - miny) / 30) + 2
    nr, nc = row1 - row0, col1 - col0
    x0, y0 = nt.c + col0 * 30, nt.f - row0 * 30
    fine = Affine(1, 0, x0, 0, -1, y0)
    core = rasterize([(g, 1) for g in bbox.geometry], out_shape=(nr, nc),
                     transform=Affine(30, 0, x0, 0, -30, y0), fill=0, dtype="uint8")

    lut_m = np.zeros(256, np.uint8)                 # MULC code -> 1..10, 0 = no data
    for i, v in enumerate(MULC_CODES):
        lut_m[v] = i + 1
    lut_o = np.zeros(256, np.uint8)                 # our value -> 1..8, 0 = non-vegetation
    for i, v in enumerate(OUR_VALUES):
        lut_o[v] = i + 1

    for mp in sorted(glob.glob(EXP + "data/mulc/**/*_MULC.tif", recursive=True)):
        comm = os.path.basename(mp).replace("_MULC.tif", "")
        with rasterio.open(mp) as m:
            foot = gpd.GeoSeries([box(*m.bounds)], crs=m.crs).to_crs(ncrs).iloc[0]
        inter = foot.intersection(bbox.unary_union).area / bbox.unary_union.area
        if inter < 0.05:
            continue
        out = EXP + f"out/mulc/{city}__{comm}.npz"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out):
            continue
        t0 = time.time()
        conf = np.zeros((9, 11), np.int64)          # ours (0 non-veg, 1..8) x MULC (0 nodata, 1..10)
        mc = np.zeros((10, nr, nc), np.uint16)      # MULC class counts per 30-m pixel
        oc = np.zeros((8, nr, nc), np.uint16)       # our class counts per 30-m pixel, where MULC valid
        nvalid = np.zeros((nr, nc), np.uint16)
        with rasterio.open(mp) as m, rasterio.open(map_path(city)) as o, \
                WarpedVRT(m, crs=ncrs, transform=fine, width=nc * SUB, height=nr * SUB,
                          resampling=Resampling.nearest) as vm, \
                WarpedVRT(o, crs=ncrs, transform=fine, width=nc * SUB, height=nr * SUB,
                          resampling=Resampling.nearest) as vo:
            for r in range(0, nr, CHUNK):
                k = min(CHUNK, nr - r)
                w = Window(0, r * SUB, nc * SUB, k * SUB)
                a = lut_m[vm.read(1, window=w)]
                if not a.any():
                    continue
                b = lut_o[vo.read(1, window=w)]
                cm = np.repeat(np.repeat(core[r:r + k], SUB, axis=0), SUB, axis=1).astype(bool)
                ok = (a > 0) & cm
                conf += np.bincount(b[ok].astype(np.int64) * 11 + a[ok], minlength=99).reshape(9, 11)
                nvalid[r:r + k] = ok.reshape(k, SUB, nc, SUB).sum(axis=(1, 3))
                for i in range(10):
                    mc[i, r:r + k] = ((a == i + 1) & ok).reshape(k, SUB, nc, SUB).sum(axis=(1, 3))
                for i in range(8):
                    oc[i, r:r + k] = ((b == i + 1) & ok).reshape(k, SUB, nc, SUB).sum(axis=(1, 3))
        if conf.sum() == 0:
            continue
        np.savez_compressed(out, conf=conf, mulc_counts=mc, our_counts=oc, nvalid=nvalid,
                            mulc_codes=np.array(MULC_CODES), our_values=np.array(OUR_VALUES),
                            overlap_share=inter, row0=row0, col0=col0)
        print(city, comm, "valid 1-m pixels", int(conf.sum()), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
