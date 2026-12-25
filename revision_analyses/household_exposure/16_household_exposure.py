"""Household-level residential greenspace exposure (Supplementary Note 9).

Residential buildings are taken from USA Structures (OCC_CLS == "Residential").  On the 30-m grid that holds the fractions of the
0.6-m map, the cover inside a 1-km circle is computed around every grid cell, so that each residential building has its own
exposure.  For every census block three values are stored for tree, shrub and grass:
  stored  block value of the main analysis (block table of step 1)
  uni     cover inside the union of the 1-km circles of the residential buildings of the block (definition in the Methods)
  hh      mean of the exposures of the residential buildings of the block (hha: weighted by footprint area)
Usage: python 16_household_exposure.py <city>      Output: out/household/<city>.csv
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import sys, os, time, warnings
import numpy as np, pandas as pd, geopandas as gpd, rasterio, pyogrio
from affine import Affine
from pyproj import Transformer
from rasterio.features import rasterize
from scipy.signal import fftconvolve
from scipy.ndimage import distance_transform_edt
warnings.filterwarnings("ignore")
DATA = config.DATA
E15 = config.W15
EXP = config.WORK
NLCD_GRID = DATA + "NLCD2024-data/Annual_NLCD_LndCov_2024_CU_C1V1.tif"
R = 1000.0; RC = int(R // 30) + 1
TYPES = ["EBF", "DBF", "ENF", "DNF", "MF", "ES", "DS", "Grass"]; FORMS = ["tree", "shrub", "grass"]


def main(city):
    t0 = time.time(); out = EXP + f"out/household/{city}.csv"
    if os.path.exists(out):
        print("exists"); return
    a = np.load(E15 + f"out/agg/{city}.npz"); b = np.load(E15 + f"out/anc/{city}.npz")
    cls = a["cls"].astype(np.float32) / 3600.0; nr, nc = cls.shape[1:]; row0, col0 = int(b["row0"]), int(b["col0"])
    mapped = (b["core"] == 1).astype(np.float64)
    F = {"tree": cls[:5].sum(0) * mapped, "shrub": cls[5:7].sum(0) * mapped, "grass": cls[7] * mapped}
    for i, t in enumerate(TYPES): F[t] = cls[i] * mapped
    with rasterio.open(NLCD_GRID) as n:
        ncrs, nt = n.crs, n.transform
    T = Affine(30, 0, nt.c + col0 * 30, 0, -30, nt.f - row0 * 30)
    blk = gpd.read_file(DATA + f"Redlining_city_tile/{city}/Census2020/{city}_BLOCK-level-GE-redline.shp")
    blk = blk.to_crs(ncrs).reset_index(drop=True); nb = len(blk)
    res = pd.DataFrame({k: blk[k].values for k in ("STATEFP20", "COUNTYFP20", "TRACTCE20", "BLOCKCE20")})
    res["pop"] = pd.to_numeric(blk["row_pop_to"], errors="coerce").values; res["grade"] = blk["grade"].values
    for k in ("edu_score", "income_s_1"): res[k] = pd.to_numeric(blk[k], errors="coerce").values if k in blk else np.nan
    for c, code in (("tree", [2, 4, 6, 8, 10]), ("shrub", [12, 13]), ("grass", [14])):
        res[f"stored_{c}"] = blk[[f"pix_{k}" for k in code]].sum(axis=1).values / blk["pix_total"].replace(0, np.nan).values

    # ---- exposure of a household at each grid cell: cover inside a 1-km circle (mapped part of the circle)
    y, x = np.mgrid[-RC:RC + 1, -RC:RC + 1]; K = (np.hypot(x, y) * 30.0 <= R).astype(np.float64)
    den = fftconvolve(mapped, K, mode="same")
    H = {c: np.where(den > 0.5, fftconvolve(F[c], K, mode="same") / np.maximum(den, 0.5), np.nan) for c in FORMS}

    # ---- residential buildings of USA Structures
    bd = pyogrio.read_dataframe(DATA + f"Redlining_city_tile/{city}/BuildingFunction/{city}_building.shp", columns=["OCC_CLS", "PRIM_OCC", "SQMETERS", "LONGITUDE", "LATITUDE"], read_geometry=False)
    occ = bd.OCC_CLS.value_counts(dropna=False).to_dict(); prim = bd[bd.OCC_CLS == "Residential"].PRIM_OCC.value_counts(dropna=False).to_dict()
    import json; json.dump({"city": city, "OCC_CLS": {str(k): int(v) for k, v in occ.items()}, "PRIM_OCC_residential": {str(k): int(v) for k, v in prim.items()}}, open(EXP + f"out/household/{city}_occ.json", "w"))
    nall = len(bd); nres = int((bd.OCC_CLS == "Residential").sum())
    tx, ty = Transformer.from_crs(4326, ncrs, always_xy=True).transform(bd.LONGITUDE.values.astype(float), bd.LATITUDE.values.astype(float))
    pts = gpd.GeoDataFrame({"sqm": pd.to_numeric(bd.SQMETERS, errors="coerce").fillna(0).values, "res": (bd.OCC_CLS == "Residential").values}, geometry=gpd.points_from_xy(tx, ty), crs=ncrs)
    j = gpd.sjoin(pts, blk[["geometry"]], how="inner", predicate="within"); j = j[~j.index.duplicated()]
    bc = ((j.geometry.x.values - T.c) / 30).astype(int); br = ((T.f - j.geometry.y.values) / 30).astype(int)
    ok = (br >= 0) & (br < nr) & (bc >= 0) & (bc < nc); j, br, bc = j[ok], br[ok], bc[ok]; bi_all = j.index_right.values.astype(int)
    res["n_all"] = np.bincount(bi_all, minlength=nb); res["sqm_all"] = np.bincount(bi_all, weights=j.sqm.values, minlength=nb)
    res["n_res"] = np.bincount(bi_all[j.res.values], minlength=nb); res["sqm_res"] = np.bincount(bi_all[j.res.values], weights=j.sqm.values[j.res.values], minlength=nb)
    res["area_km2"] = blk.geometry.area.values / 1e6
    # households of a block: its residential structures; if it has none, all its structures; if it has no structure, its interior point
    use = j.res.values | (res["n_res"].values[bi_all] == 0)
    rp = blk.geometry.representative_point(); pc = ((rp.x.values - T.c) / 30).astype(int); pr = ((T.f - rp.y.values) / 30).astype(int)
    none = np.flatnonzero((res["n_all"].values == 0) & (pr >= 0) & (pr < nr) & (pc >= 0) & (pc < nc))
    bi = np.r_[bi_all[use], none]; w = np.r_[np.maximum(j.sqm.values[use], 1.0), np.ones(len(none))]; br = np.r_[br[use], pr[none]]; bc = np.r_[bc[use], pc[none]]
    res["hh_source"] = np.where(res["n_res"] > 0, "residential", np.where(res["n_all"] > 0, "any structure", "interior point"))
    for c in FORMS:
        v = H[c][br, bc]; g = np.isfinite(v)
        s = np.bincount(bi[g], weights=v[g], minlength=nb); k = np.bincount(bi[g], minlength=nb); res[f"hh_{c}"] = np.where(k > 0, s / np.maximum(k, 1), np.nan)
        s = np.bincount(bi[g], weights=v[g] * w[g], minlength=nb); k = np.bincount(bi[g], weights=w[g], minlength=nb); res[f"hha_{c}"] = np.where(k > 0, s / np.maximum(k, 1e-9), np.nan)
        s2 = np.bincount(bi[g], weights=v[g] ** 2, minlength=nb); kk = np.bincount(bi[g], minlength=nb)
        res[f"hhsd_{c}"] = np.where(kk > 1, np.sqrt(np.maximum(s2 / np.maximum(kk, 1) - (np.bincount(bi[g], weights=v[g], minlength=nb) / np.maximum(kk, 1)) ** 2, 0)), np.nan)

    # ---- union of the circles of the residential buildings of each block
    def region_mean(rows, cols, radius_m, pad, names):
        r1, r2, c1, c2 = max(rows.min() - pad, 0), min(rows.max() + pad + 1, nr), max(cols.min() - pad, 0), min(cols.max() + pad + 1, nc)
        m = np.ones((r2 - r1, c2 - c1), bool); m[rows - r1, cols - c1] = False
        u = distance_transform_edt(m) * 30.0 <= radius_m; d = mapped[r1:r2, c1:c2][u].sum()
        return [F[c][r1:r2, c1:c2][u].sum() / d if d > 0 else np.nan for c in names] + [u.sum() * 900 / 1e6, d / max(u.sum(), 1)]
    o = np.argsort(bi, kind="stable"); bi_s, br_s, bc_s = bi[o], br[o], bc[o]; st = np.r_[0, np.flatnonzero(np.diff(bi_s)) + 1, len(bi_s)]
    NU = FORMS + TYPES; U = np.full((nb, len(NU) + 2), np.nan)
    for s, e in zip(st[:-1], st[1:]):
        if e > s: U[bi_s[s], :] = region_mean(br_s[s:e], bc_s[s:e], R, RC, NU)
    for i, c in enumerate(NU): res[f"uni_{c}"] = U[:, i]
    res["uni_km2"] = U[:, -2]; res["uni_mapped"] = U[:, -1]
    ids = rasterize(((g, i + 1) for i, g in enumerate(blk.geometry) if g is not None and not g.is_empty), out_shape=(nr, nc), transform=T, fill=0, dtype="int32")
    npix = np.bincount(ids.ravel(), minlength=nb + 1)[1:]
    for c in FORMS: res[f"blk_{c}"] = np.where(npix > 0, np.bincount(ids.ravel(), weights=F[c].ravel(), minlength=nb + 1)[1:] / np.maximum(np.bincount(ids.ravel(), weights=mapped.ravel(), minlength=nb + 1)[1:], 1e-9), np.nan)
    cxy = blk.geometry.unary_union.centroid; res["dist_centre_km"] = np.hypot(rp.x.values - cxy.x, rp.y.values - cxy.y) / 1e3
    res.insert(0, "city", city); res.to_csv(out, index=False)
    pop = res["pop"].fillna(0)
    print(f"{city}: blocks {nb}, structures {nall}, residential {nres} ({int(j.res.sum())} inside blocks), population in blocks without a residential structure {pop[res.n_res == 0].sum() / max(pop.sum(), 1):.3f}, without any structure {pop[res.n_all == 0].sum() / max(pop.sum(), 1):.3f}, "
          f"OCC_CLS {occ}, residential PRIM_OCC {prim}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
