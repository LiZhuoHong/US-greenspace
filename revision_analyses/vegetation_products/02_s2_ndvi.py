"""Summer Sentinel-2 NDVI of each city on the 30-m NLCD grid of ../nlcd_comparison.

Scenes: Sentinel-2 L2A (Planetary Computer), 1 June - 31 August of the city's NAIP year (15 May - 30 September
where fewer than three scenes are found), least cloudy first.
NDVI is computed at 10 m on a grid nested in the NLCD grid, cloud/shadow/snow/water-free pixels only (SCL),
the per-pixel median over scenes is taken, and the 3 x 3 pixels are averaged to 30 m.
Output: out/s2/<city>.npz (ndvi float32 with NaN, n_valid10 uint8)      Usage: python 02_s2_ndvi.py <city>
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import sys, os, json, time, warnings, urllib.request
import numpy as np
import rasterio
from affine import Affine
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from pyproj import Transformer
warnings.filterwarnings("ignore")
DATA = config.DATA
E15 = config.W15
EXP = config.W24
NLCD_GRID = DATA + "NLCD2024-data/Annual_NLCD_LndCov_2024_CU_C1V1.tif"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
MAX_PER_TILE, MAX_ITEMS = 4, 16


def get(url, data=None, tries=6):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", "User-Agent": "python-urllib"})
            return json.load(urllib.request.urlopen(req, timeout=90))
        except Exception as e:
            err = e; time.sleep(5 + 15 * i)
    raise err


def search(bbox, year, d0, d1, cloud):
    body = dict(collections=["sentinel-2-l2a"], bbox=bbox, datetime=f"{year}-{d0}T00:00:00Z/{year}-{d1}T23:59:59Z",
                query={"eo:cloud_cover": {"lt": cloud}}, limit=200)
    return get(STAC, json.dumps(body).encode())["features"]


def main(city):
    t0 = time.time(); out = EXP + f"out/s2/{city}.npz"
    if os.path.exists(out):
        print("exists"); return
    b = np.load(E15 + f"out/anc/{city}.npz"); row0, col0, nr, nc = int(b["row0"]), int(b["col0"]), int(b["nr"]), int(b["nc"]); year = int(b["naip_year"])
    with rasterio.open(NLCD_GRID) as n:
        ncrs, nt = n.crs, n.transform
    x0, y0 = nt.c + col0 * 30, nt.f - row0 * 30
    g10 = Affine(10, 0, x0, 0, -10, y0); H, Wd = nr * 3, nc * 3
    tl = Transformer.from_crs(ncrs, 4326, always_xy=True)
    xs = [x0, x0 + nc * 30, x0, x0 + nc * 30]; ys = [y0, y0, y0 - nr * 30, y0 - nr * 30]
    lon, lat = tl.transform(xs, ys); bbox = [min(lon), min(lat), max(lon), max(lat)]
    feats = search(bbox, year, "06-01", "08-31", 10)
    if len({f["properties"]["s2:mgrs_tile"] for f in feats}) == 0 or len(feats) < 3:
        feats = search(bbox, year, "05-15", "09-30", 30)
    feats.sort(key=lambda f: (f["properties"]["eo:cloud_cover"], -float(f["properties"].get("s2:processing_baseline", "0"))))
    per, chosen, seen = {}, [], set()
    for f in feats:
        k = f["properties"]["s2:mgrs_tile"]
        if (k, f["properties"]["datetime"][:13]) in seen:      # the same acquisition, reprocessed
            continue
        seen.add((k, f["properties"]["datetime"][:13]))
        if per.get(k, 0) < MAX_PER_TILE:
            per[k] = per.get(k, 0) + 1; chosen.append(f)
    chosen = chosen[:MAX_ITEMS]
    token = get("https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a")["token"]
    kw = dict(crs=ncrs, transform=g10, width=Wd, height=H)
    stack, used = [], []
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="120", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="5",
                      CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_CACHEMAX=512):
        for f in chosen:
            try:
                arr = {}
                for band, res in (("B04", Resampling.nearest), ("B08", Resampling.nearest), ("SCL", Resampling.nearest)):
                    with rasterio.open("/vsicurl/" + f["assets"][band]["href"] + "?" + token) as src, WarpedVRT(src, resampling=res, **kw) as v:
                        arr[band] = v.read(1)
            except Exception as e:
                print("  FAILED", f["id"], repr(e)[:120], flush=True); continue
            off = 1000.0 if float(f["properties"].get("s2:processing_baseline", "0")) >= 4.0 else 0.0
            red = arr["B04"].astype(np.float32) - off; nir = arr["B08"].astype(np.float32) - off
            ok = (arr["B04"] > 0) & (arr["B08"] > 0) & np.isin(arr["SCL"], [4, 5, 7]) & (red + nir > 0)   # vegetation, bare soil, unclassified
            nd = np.full((H, Wd), -32768, np.int16)
            nd[ok] = np.clip(np.round(1e4 * (nir[ok] - red[ok]) / (nir[ok] + red[ok])), -10000, 10000).astype(np.int16)
            if ok.any():
                stack.append(nd); used.append((f["id"], f["properties"]["datetime"][:10], f["properties"]["eo:cloud_cover"], float(ok.mean())))
            print(f"  {f['id']} valid {ok.mean():.2f} {time.time() - t0:.0f}s", flush=True)
            del arr, red, nir, ok
    if not stack:
        raise SystemExit("no usable scene")
    ndvi10 = np.full((H, Wd), np.nan, np.float32); nobs = np.zeros((H, Wd), np.uint8)
    for r in range(0, H, 600):                      # median over scenes, in strips to limit memory
        s = np.stack([x[r:r + 600] for x in stack]).astype(np.float32); s[s == -32768] = np.nan
        nobs[r:r + 600] = np.isfinite(s).sum(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); ndvi10[r:r + 600] = np.nanmedian(s, axis=0) / 1e4
    v = np.isfinite(ndvi10).reshape(nr, 3, nc, 3)
    sm = np.where(np.isfinite(ndvi10), ndvi10, 0).reshape(nr, 3, nc, 3).sum((1, 3)); n9 = v.sum((1, 3)).astype(np.uint8)
    ndvi = np.where(n9 > 0, sm / np.maximum(n9, 1), np.nan).astype(np.float32)
    np.savez_compressed(out, ndvi=ndvi, n_valid10=n9, n_obs_median=np.uint8(np.median(nobs[nobs > 0]) if (nobs > 0).any() else 0),
                        scenes=np.array(json.dumps(used)), year=year)
    print(f"{city}: year {year}, scenes {len(used)}/{len(chosen)}, valid 30-m pixels {np.isfinite(ndvi).mean():.3f}, mean NDVI {np.nanmean(ndvi):.3f}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
