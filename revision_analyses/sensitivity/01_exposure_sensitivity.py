"""Block-level greenspace exposure for several buffer radii and distance-decay kernels (Supplementary Note 2).

For each city, the tree / shrub / grass fractions of the 0.6-m map on the 30-m NLCD (Albers) grid are averaged around every
grid cell with (i) circular buffers of 250 m, 500 m, 1 km and 2 km and (ii) two distance-decay kernels.  Because the map
stops at the city extent (the bounding box of the HOLC map), each average is taken over the mapped part of the buffer and
the mapped share of the buffer is kept, so that blocks near the edge can be identified.  A census block gets the mean of
the cells whose centres fall inside it, i.e. the average over all locations in the block.
Output: out/exposure/<city>.csv      Usage: python 01_exposure_sensitivity.py <city>
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import sys, os, time, warnings
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from affine import Affine
from rasterio.features import rasterize
from scipy.signal import fftconvolve
warnings.filterwarnings("ignore")
DATA = config.DATA
E15 = config.W15
EXP = config.WORK
NLCD_GRID = DATA + "NLCD2024-data/Annual_NLCD_LndCov_2024_CU_C1V1.tif"
RADII = [250, 500, 1000, 2000]
GRADE = {"A": 1, "B": 2, "C": 3, "D": 4}


def kernels():
    n = 2000 // 30 + 1; y, x = np.mgrid[-n:n + 1, -n:n + 1]; d = np.hypot(x, y) * 30.0; K = {}
    for r in RADII:
        K[f"r{r}"] = (d <= r).astype(np.float64)
    K["gauss"] = np.where(d <= 2000, np.exp(-0.5 * (d / 500.0) ** 2), 0.0)        # Gaussian decay, sigma 500 m
    K["exp"] = np.where(d <= 2000, np.exp(-d / 400.0), 0.0)                       # exponential decay, e-folding 400 m
    return K


def main(city):
    t0 = time.time(); out = EXP + f"out/exposure/{city}.csv"
    if os.path.exists(out):
        print("exists"); return
    a = np.load(E15 + f"out/agg/{city}.npz"); b = np.load(E15 + f"out/anc/{city}.npz")
    cls = a["cls"].astype(np.float32) / 3600.0; nr, nc = cls.shape[1:]; row0, col0 = int(b["row0"]), int(b["col0"])
    mapped = (b["core"] == 1).astype(np.float64)
    F = {"tree": cls[:5].sum(0), "shrub": cls[5:7].sum(0), "grass": cls[7]}
    with rasterio.open(NLCD_GRID) as n:
        ncrs, nt = n.crs, n.transform
    T = Affine(30, 0, nt.c + col0 * 30, 0, -30, nt.f - row0 * 30)
    blk = gpd.read_file(DATA + f"Redlining_city_tile/{city}/Census2020/{city}_BLOCK-level-GE-redline.shp").to_crs(ncrs).reset_index(drop=True)
    holc = gpd.read_file(DATA + f"Redlining_city_tile/{city}/redlining/{city}_clipped.shp").to_crs(ncrs)
    ids = rasterize(((g, i + 1) for i, g in enumerate(blk.geometry) if g is not None and not g.is_empty), out_shape=(nr, nc), transform=T, fill=0, dtype="int32")
    nb = len(blk); npix = np.bincount(ids.ravel(), minlength=nb + 1)[1:]
    rp = blk.geometry.representative_point(); cc = ((rp.x.values - T.c) / 30).astype(int); rr = ((T.f - rp.y.values) / 30).astype(int)
    inside = (rr >= 0) & (rr < nr) & (cc >= 0) & (cc < nc); rr_c, cc_c = np.clip(rr, 0, nr - 1), np.clip(cc, 0, nc - 1)
    res = pd.DataFrame({k: blk[k].values for k in ("STATEFP20", "COUNTYFP20", "TRACTCE20", "BLOCKCE20") if k in blk})
    res["pop"] = blk["row_pop_to"].values if "row_pop_to" in blk else np.nan
    res["grade_paper"] = blk["grade"].values if "grade" in blk else None
    # independent rule for the block grade: grade of the HOLC polygon that contains the block's interior point
    j = gpd.sjoin(gpd.GeoDataFrame(geometry=rp, crs=ncrs), holc[["grade", "geometry"]], how="left", predicate="within")
    res["grade_point"] = j[~j.index.duplicated()]["grade"].reindex(range(nb)).values
    res["area_m2"] = blk.geometry.area.values; res["npix"] = npix; res["in_grid"] = inside
    for c, code in (("tree", [2, 4, 6, 8, 10]), ("shrub", [12, 13]), ("grass", [14])):           # block values used in the paper (block table of step 1), for comparison
        cols = [f"pix_{k}" for k in code if f"pix_{k}" in blk]
        if cols and "pix_total" in blk: res[f"paper_{c}"] = blk[cols].sum(axis=1).values / blk["pix_total"].replace(0, np.nan).values

    def zonal(arr):
        s = np.bincount(ids.ravel(), weights=arr.ravel(), minlength=nb + 1)[1:]
        v = np.where(npix > 0, s / np.maximum(npix, 1), arr[rr_c, cc_c])
        return np.where((npix > 0) | inside, v, np.nan)

    for name, K in kernels().items():
        den = fftconvolve(mapped, K, mode="same"); cov = np.clip(den / K.sum(), 0, 1)
        res[f"cov_{name}"] = zonal(cov)
        for c, f in F.items():
            num = fftconvolve(f * mapped, K, mode="same")
            res[f"{c}_{name}"] = zonal(np.where(den > 0.5, num / np.maximum(den, 0.5), 0.0)) * 100          # % of the mapped part of the buffer
            if name == "r1000":
                res[f"{c}_{name}_trunc"] = zonal(num / K.sum()) * 100                                       # unmapped part counted as no vegetation
    for c, f in F.items():
        res[f"{c}_block"] = zonal(f * mapped) * 100                                                     # cover inside the block itself (no buffer)
    res.insert(0, "city", city); res.to_csv(out, index=False)
    print(f"{city}: {nb} blocks, population {np.nansum(res['pop']):.0f}, grid {nr}x{nc}, blocks without a cell {int((npix == 0).sum())}, "
          f"1-km coverage < 0.99 for {np.mean(res['cov_r1000'] < 0.99):.2f} of blocks, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
