"""Aggregate two more layers of each city to the 30-m NLCD grid of ../nlcd_comparison:
  - the Meta/WRI 1-m canopy height tiles that were an input to our mapping (height in m, 0 = no canopy)
  - the 10-m GLC_FCS10 tiles that supplied the training labels
Both are stored tile by tile on the grid of the 0.6-m product, and neighbouring tiles overlap.  Each 30-m NLCD pixel is
assigned to the first tile that contains it completely, so that no area is counted twice.  The tile is then sampled on a
1-m grid nested in the NLCD grid (900 sub-pixels per NLCD pixel).  We keep per-pixel counts and, for the city core, the
cross-tabulation of canopy height and of GLC_FCS10 class against the classes of our final map.
Output: out/tiles/<city>.npz      Usage: python 01_meta_glc_tiles.py <city>
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import sys, os, glob, time, warnings
import numpy as np
import rasterio
from affine import Affine
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from rasterio.enums import Resampling
from pyproj import Transformer
from multiprocessing import Pool
warnings.filterwarnings("ignore")
DATA = config.DATA
E15 = config.W15
EXP = config.W24
NLCD_GRID = DATA + "NLCD2024-data/Annual_NLCD_LndCov_2024_CU_C1V1.tif"
SUB, CHUNK = 30, 120
CLASS_VALUES = [2, 4, 6, 8, 10, 12, 13, 14]
GLC_GROUP = {1: [51, 52, 61, 62, 71, 72, 81, 82, 91, 92], 2: [120, 121, 122], 3: [130], 4: [10, 11, 12, 20],
             5: [180, 181, 182, 183, 184, 185, 186, 187], 6: [190, 191, 192], 7: [210]}      # 8 = everything else
GLC_NAMES = ["cover", "tree", "shrub", "grass", "cropland", "wetland", "impervious", "water", "other"]
META_NAMES = ["cover", "ge1m", "ge3m", "ge5m", "sum_height"]
G = {}


def map_path(city):
    return config.map_path(city)


def bs(a):
    h, w = a.shape
    return a.reshape(h // SUB, SUB, w // SUB, SUB).sum(axis=(1, 3), dtype=np.uint32)


def work(k):
    """All 30-m pixels owned by tile k."""
    own = G["owner"] == k
    if not own.any():
        return None
    rows = np.where(own.any(1))[0]; cols = np.where(own.any(0))[0]; ra, rb, ca, cb = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    kw = dict(crs=G["ncrs"], transform=G["fine"], width=G["nc"] * SUB, height=G["nr"] * SUB, resampling=Resampling.nearest)
    meta = np.zeros((5, rb - ra, cb - ca), np.uint32); glc = np.zeros((9, rb - ra, cb - ca), np.uint32)
    xt_meta = np.zeros((61, 9), np.int64); xt_glc = np.zeros((256, 9), np.int64)
    mt = G["tiles"][k]; gt = mt.replace("/Meta_060m/", "/GLC_060m/").replace("_meta.tif", "_glc.tif"); has_g = os.path.exists(gt)
    with rasterio.open(G["map"]) as msrc, WarpedVRT(msrc, **kw) as mvrt, rasterio.open(mt) as src, WarpedVRT(src, src_nodata=255, nodata=255, **kw) as v:
        gsrc = rasterio.open(gt) if has_g else None
        gv = WarpedVRT(gsrc, src_nodata=255, nodata=255, **kw) if has_g else None
        for rr in range(ra, rb, CHUNK):
            n = min(CHUNK, rb - rr); win = Window(ca * SUB, rr * SUB, (cb - ca) * SUB, n * SUB); sl = (slice(rr - ra, rr - ra + n), slice(None))
            up = lambda m: np.repeat(np.repeat(m, SUB, axis=0), SUB, axis=1)
            mine = up(own[rr:rr + n, ca:cb])
            if not mine.any():
                continue
            inc = mine & up(G["core"][rr:rr + n, ca:cb])                       # cross-tabulations: city core only
            o = G["lut_c"][mvrt.read(1, window=win)]
            a = v.read(1, window=win); cov = (a != 255) & mine; h = np.where(cov, a, 0)
            meta[0][sl] += bs(cov); meta[1][sl] += bs(h >= 1); meta[2][sl] += bs(h >= 3); meta[3][sl] += bs(h >= 5); meta[4][sl] += bs(h.astype(np.uint32))
            xt_meta += np.bincount((np.minimum(h, 60).astype(np.int64) * 9 + o)[cov & inc], minlength=61 * 9).reshape(61, 9)
            if has_g:
                g = gv.read(1, window=win); cov = (g != 255) & mine; gg = G["lut_g"][g]
                glc[0][sl] += bs(cov)
                for j in range(1, 9):
                    glc[j][sl] += bs((gg == j) & cov)
                xt_glc += np.bincount((g.astype(np.int64) * 9 + o)[cov & inc], minlength=256 * 9).reshape(256, 9)
        if has_g:
            gv.close(); gsrc.close()
    return ra, rb, ca, cb, meta, glc, xt_meta, xt_glc, has_g


def main(city):
    t0 = time.time(); out = EXP + f"out/tiles/{city}.npz"
    if os.path.exists(out):
        print("exists"); return
    b = np.load(E15 + f"out/anc/{city}.npz"); row0, col0, nr, nc = int(b["row0"]), int(b["col0"]), int(b["nr"]), int(b["nc"])
    with rasterio.open(NLCD_GRID) as n:
        ncrs, nt = n.crs, n.transform
    x0, y0 = nt.c + col0 * 30, nt.f - row0 * 30
    tiles = sorted(glob.glob(DATA + f"Redlining_city_tile/{city}/Meta_060m/*_meta.tif"))
    # owner of every 30-m pixel: the first tile whose extent contains all four pixel corners (2-m margin)
    ii, jj = np.meshgrid(np.arange(nr + 1), np.arange(nc + 1), indexing="ij")
    lon, lat = Transformer.from_crs(ncrs, 4326, always_xy=True).transform(x0 + jj * 30.0, y0 - ii * 30.0)
    owner = np.full((nr, nc), -1, np.int32); eps = 2e-5
    for k, f in enumerate(tiles):
        with rasterio.open(f) as s:
            B = s.bounds
        ins = (lon > B.left + eps) & (lon < B.right - eps) & (lat > B.bottom + eps) & (lat < B.top - eps)
        full = ins[:-1, :-1] & ins[1:, :-1] & ins[:-1, 1:] & ins[1:, 1:]
        owner[full & (owner < 0)] = k
    lut_c = np.zeros(256, np.int64)
    for i, v in enumerate(CLASS_VALUES): lut_c[v] = i + 1
    lut_g = np.full(256, 8, np.uint8)
    for g, codes in GLC_GROUP.items():
        for c in codes: lut_g[c] = g
    G.update(owner=owner, core=b["core"] == 1, tiles=tiles, map=map_path(city), ncrs=ncrs, fine=Affine(30 / SUB, 0, x0, 0, -30 / SUB, y0), nr=nr, nc=nc, lut_c=lut_c, lut_g=lut_g)
    meta = np.zeros((5, nr, nc), np.uint32); glc = np.zeros((9, nr, nc), np.uint32)
    xt_meta = np.zeros((61, 9), np.int64); xt_glc = np.zeros((256, 9), np.int64); n_glc = 0
    ncpu = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    with Pool(ncpu) as pool:                                                # fork: workers inherit G
        for i, r in enumerate(pool.imap_unordered(work, range(len(tiles)))):
            if r is None: continue
            ra, rb, ca, cb, m, g, xm, xg, hg = r
            meta[:, ra:rb, ca:cb] += m; glc[:, ra:rb, ca:cb] += g; xt_meta += xm; xt_glc += xg; n_glc += hg
            print(f"  tile {i + 1}/{len(tiles)} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(out, meta=meta, glc=glc, xt_meta=xt_meta, xt_glc=xt_glc, owner=owner.astype(np.int16), row0=row0, col0=col0, sub=SUB,
                        meta_names=np.array(META_NAMES), glc_names=np.array(GLC_NAMES), n_tiles=len(tiles), n_glc_tiles=n_glc)
    c = meta[0] > 0
    print(f"{city}: tiles {len(tiles)} (GLC {n_glc}), canopy>=3m {meta[2][c].sum() / meta[0][c].sum():.3f}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
