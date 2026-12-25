"""Extract comparison layers for each city on the same 30-m NLCD grid used in step 01.

Layers: city-core mask, HOLC grade, Annual NLCD land cover (year matched to the NAIP
acquisition year, plus 2021 and 2024), Annual NLCD fractional impervious surface,
USFS/NLCD tree canopy cover, and ESA WorldCover 2021 (10 m, counted in 3 x 3 sub-pixels).

Output: out/anc/<city>.npz.   Usage: python 02_ancillary_layers.py [city ...]
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import sys, os, re, glob, math, collections, warnings
import numpy as np
import rasterio
import geopandas as gpd
from affine import Affine
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from rasterio.enums import Resampling
from rasterio.features import rasterize

warnings.filterwarnings("ignore")
DATA = config.DATA
EXP = config.W15
NLCD_GRID = DATA + "NLCD2024-data/Annual_NLCD_LndCov_2024_CU_C1V1.tif"
WC_URL = ("/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
          "ESA_WorldCover_10m_2021_v200_{t}_Map.tif")
WC_CLASSES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
GRADE = {"A": 1, "B": 2, "C": 3, "D": 4}


def lc_path(year):
    if year == 2024:
        return NLCD_GRID
    return EXP + f"data/nlcd/Annual_NLCD_LndCov_{year}_CU_C1V1.tif"


def naip_year(city):
    files = os.listdir(DATA + f"Redlining_city_tile/{city}/result_Nowater")
    yrs = collections.Counter()
    for f in files:
        m = re.search(r"_(20\d\d)\d{4}", f)
        if m:
            yrs[int(m.group(1))] += 1
    top = max(yrs.values())
    return max(y for y, n in yrs.items() if n == top), dict(yrs)


def grid(city, ncrs, nt):
    bbox = gpd.read_file(DATA + f"Redlining_city_tile/{city}/{city}_bbox.shp")
    minx, miny, maxx, maxy = bbox.to_crs(ncrs).total_bounds
    col0 = math.floor((minx - nt.c) / 30) - 2
    col1 = math.ceil((maxx - nt.c) / 30) + 2
    row0 = math.floor((nt.f - maxy) / 30) - 2
    row1 = math.ceil((nt.f - miny) / 30) + 2
    return bbox, row0, col0, row1 - row0, col1 - col0


def wc_tiles(lon0, lat0, lon1, lat1):
    out = []
    for la in range(int(math.floor(lat0 / 3) * 3), int(math.floor(lat1 / 3) * 3) + 1, 3):
        for lo in range(int(math.floor(lon0 / 3) * 3), int(math.floor(lon1 / 3) * 3) + 1, 3):
            ns = "N" if la >= 0 else "S"
            ew = "E" if lo >= 0 else "W"
            out.append(f"{ns}{abs(la):02d}{ew}{abs(lo):03d}")
    return out


def main(city):
    out = EXP + f"out/anc/{city}.npz"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        return
    with rasterio.open(NLCD_GRID) as n:
        ncrs, nt = n.crs, n.transform
    bbox, row0, col0, nr, nc = grid(city, ncrs, nt)
    x0, y0 = nt.c + col0 * 30, nt.f - row0 * 30
    t30 = Affine(30, 0, x0, 0, -30, y0)
    win = Window(col0, row0, nc, nr)
    year, year_counts = naip_year(city)

    core = rasterize([(g, 1) for g in bbox.to_crs(ncrs).geometry], out_shape=(nr, nc),
                     transform=t30, fill=0, dtype="uint8")
    holc = gpd.read_file(DATA + f"Redlining_city_tile/{city}/redlining/{city}_clipped.shp").to_crs(ncrs)
    holc = holc[holc["grade"].isin(list(GRADE))]
    shapes = [(g, GRADE[k]) for g, k in zip(holc.geometry, holc["grade"]) if g is not None and not g.is_empty]
    grade = rasterize(shapes, out_shape=(nr, nc), transform=t30, fill=0, dtype="uint8") if shapes \
        else np.zeros((nr, nc), np.uint8)

    res = dict(core=core, grade=grade, row0=row0, col0=col0, nr=nr, nc=nc, naip_year=year,
               naip_year_counts=str(year_counts))
    for tag, y in (("lc_match", year), ("lc_2021", 2021), ("lc_2024", 2024)):
        with rasterio.open(lc_path(y)) as s:
            assert s.transform == nt, "NLCD grids differ"
            res[tag] = s.read(1, window=win)
    with rasterio.open(EXP + f"data/fctimp/Annual_NLCD_FctImp_{year}_CU_C1V1.tif") as s:
        assert s.transform == nt, "impervious grid differs"
        res["imp_match"] = s.read(1, window=win)

    tcc = EXP + f"data/tcc/nlcd_tcc_conus_wgs84_v2023-5_{year}0101_{year}1231.tif"
    import time
    for _ in range(120):                      # wait (up to an hour) for the download of this year
        if os.path.exists(EXP + f"data/tcc/done_{year}"):
            break
        time.sleep(30)
    else:
        print(city, "tree canopy cover not available for", year, flush=True)
        return
    with rasterio.open(tcc) as s, WarpedVRT(s, crs=ncrs, transform=t30, width=nc, height=nr,
                                            resampling=Resampling.nearest) as v:
        res["tcc_match"] = v.read(1)

    # ESA WorldCover 2021: count 10-m sub-pixels per class inside each 30-m pixel
    lon0, lat0, lon1, lat1 = bbox.to_crs(4326).total_bounds
    t10 = Affine(10, 0, x0, 0, -10, y0)
    wc = np.zeros((nr * 3, nc * 3), np.uint8)
    for t in wc_tiles(lon0 - 0.02, lat0 - 0.02, lon1 + 0.02, lat1 + 0.02):
        try:
            with rasterio.open(WC_URL.format(t=t)) as s, WarpedVRT(
                    s, crs=ncrs, transform=t10, width=nc * 3, height=nr * 3,
                    resampling=Resampling.nearest) as v:
                a = v.read(1)
                wc = np.where(wc == 0, a, wc)
        except Exception as e:
            print("  WorldCover tile", t, "not read:", str(e)[:80])
    wcc = np.zeros((len(WC_CLASSES), nr, nc), np.uint8)
    for i, c in enumerate(WC_CLASSES):
        wcc[i] = (wc == c).reshape(nr, 3, nc, 3).sum(axis=(1, 3))
    res["wc_counts"] = wcc
    res["wc_classes"] = np.array(WC_CLASSES)
    np.savez_compressed(out + ".tmp.npz", **res)
    os.replace(out + ".tmp.npz", out)
    print(city, year, "core px", int(core.sum()), "graded px", int((grade > 0).sum()),
          "WorldCover filled", round(float((wc > 0).mean()), 3), flush=True)


if __name__ == "__main__":
    cities = sys.argv[1:] or [l.strip() for l in open(os.path.join(_HERE, "cities.txt"))]
    env = rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                       GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2")
    with env:
        for c in cities:
            try:
                main(c)
            except Exception as e:
                print("FAILED", c, repr(e)[:200], flush=True)
