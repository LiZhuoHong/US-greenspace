"""USFS/NLCD tree canopy cover of one year for every city on the common 30-m grid (for the temporal-mismatch analysis).
The national raster is unzipped to node-local scratch, read, and removed.  Output: out/tcc_years/<year>.npz (one uint8 array per city)."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import sys, os, zipfile, shutil, time, warnings
import numpy as np, rasterio
from affine import Affine
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
warnings.filterwarnings("ignore")
DATA = config.DATA
E15 = config.W15
EXP = config.WORK
year = int(sys.argv[1]); t0 = time.time(); out = EXP + f"out/tcc_years/{year}.npz"
if os.path.exists(out): raise SystemExit("exists")
name = f"nlcd_tcc_conus_wgs84_v2023-5_{year}0101_{year}1231.tif"; tif = E15 + "data/tcc/" + name; tmp = None
if not os.path.exists(tif):
    tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"tcc_{year}_{os.getpid()}"); os.makedirs(tmp, exist_ok=True)
    with zipfile.ZipFile(E15 + f"data/tcc/nlcd_tcc_CONUS_{year}_v2023-5_wgs84.zip") as z:
        member = [m for m in z.namelist() if m.endswith(".tif")][0]; z.extract(member, tmp); tif = os.path.join(tmp, member)
    print("unzipped", f"{time.time() - t0:.0f}s", flush=True)
with rasterio.open(DATA + "NLCD2024-data/Annual_NLCD_LndCov_2024_CU_C1V1.tif") as n: ncrs, nt = n.crs, n.transform
res = {}
with rasterio.open(tif) as s:
    for city in [l.strip() for l in open(os.path.join(_HERE, "cities.txt")) if l.strip()]:
        b = np.load(E15 + f"out/anc/{city}.npz"); nr, nc = int(b["nr"]), int(b["nc"])
        t30 = Affine(30, 0, nt.c + int(b["col0"]) * 30, 0, -30, nt.f - int(b["row0"]) * 30)
        with WarpedVRT(s, crs=ncrs, transform=t30, width=nc, height=nr, resampling=Resampling.nearest) as v:
            res[city] = v.read(1)
np.savez_compressed(out, **res)
if tmp: shutil.rmtree(tmp, ignore_errors=True)
b = np.load(E15 + "out/anc/Akron__OH.npz")
print(year, "done", f"{time.time() - t0:.0f}s", "Akron identical to matched-year layer:", bool((res["Akron__OH"] == b["tcc_match"]).all()) if int(b["naip_year"]) == year else "n/a")
