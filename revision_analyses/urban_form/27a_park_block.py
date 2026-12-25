"""Park surroundings of every census block (Supplementary Note 6).

Parks are the ParkServe polygons stored with the project (one file per city).  They are rasterised on a 20-m grid; for the
representative point of each block the script stores the share of park land inside a 1-km circle, the distance to the nearest
park, and the share of the block itself that is park.
Usage: python 27a_park_block.py <city>      Output: out/parks/<city>.csv
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import sys, os, warnings
import numpy as np, pandas as pd, geopandas as gpd, pyogrio
from affine import Affine
from rasterio.features import rasterize
from scipy.signal import fftconvolve
from scipy.ndimage import distance_transform_edt
warnings.filterwarnings("ignore")
DATA = config.DATA; EXP = config.WORK
RES, R = 20.0, 1000.0


def main(city):
    out = EXP + f"out/parks/{city}.csv"
    if os.path.exists(out): print("exists"); return
    blk = gpd.read_file(DATA + f"Redlining_city_tile/{city}/Census2020/{city}_BLOCK-level-GE-redline.shp", columns=["STATEFP20", "COUNTYFP20", "TRACTCE20", "BLOCKCE20"])
    utm = blk.estimate_utm_crs(); blk = blk.to_crs(utm).reset_index(drop=True)
    res = pd.DataFrame({k: blk[k].values for k in ("STATEFP20", "COUNTYFP20", "TRACTCE20", "BLOCKCE20")})
    pk = pyogrio.read_dataframe(DATA + f"Park_validation/{city}.shp", columns=["Park_Acces", "Park_Size_"]).to_crs(utm); pk = pk[~pk.geometry.is_empty & pk.geometry.notna()]
    x0, y0, x1, y1 = blk.total_bounds; x0 -= R + 200; y0 -= R + 200; x1 += R + 200; y1 += R + 200
    nc, nr = int(np.ceil((x1 - x0) / RES)), int(np.ceil((y1 - y0) / RES)); T = Affine(RES, 0, x0, 0, -RES, y1)
    P = rasterize(((g, 1) for g in pk.geometry), out_shape=(nr, nc), transform=T, fill=0, dtype="uint8", all_touched=False) if len(pk) else np.zeros((nr, nc), "uint8")
    rc = int(R // RES) + 1; yy, xx = np.mgrid[-rc:rc + 1, -rc:rc + 1]; K = (np.hypot(xx, yy) * RES <= R).astype(np.float32)
    share = fftconvolve(P.astype(np.float32), K, mode="same") / K.sum()
    dist = distance_transform_edt(P == 0) * RES if P.any() else np.full(P.shape, np.nan)
    pt = blk.geometry.representative_point(); col = np.clip(((pt.x.values - x0) / RES).astype(int), 0, nc - 1); row = np.clip(((y1 - pt.y.values) / RES).astype(int), 0, nr - 1)
    res["park1k"] = np.clip(share[row, col], 0, 1); res["park_dist_m"] = dist[row, col]; res["park_here"] = P[row, col]
    res["x_utm"] = pt.x.values; res["y_utm"] = pt.y.values; res["n_parks"] = len(pk)
    res.to_csv(out, index=False); print(city, len(res), "blocks", len(pk), "parks | mean park share within 1 km %.3f | median distance %.0f m" % (res.park1k.mean(), np.nanmedian(res.park_dist_m)), "| grid", nr, nc, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
