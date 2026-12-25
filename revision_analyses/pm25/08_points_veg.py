"""Vegetation around the ground monitors: share of trees, shrubs and grass of the 0.6-m map (30-m aggregates on the
NLCD Albers grid, as used for Supplementary Note 2) within 100 m, 250 m, 500 m and 1 km of every EPA AQS site and PurpleAir sensor that lies inside a mapped city.
Output: out/points_veg.parquet"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import os, glob, numpy as np, pandas as pd, rasterio
from pyproj import Transformer
B = config.WORK; E = config.AGG30
with rasterio.open(config.DATA + '/NLCD2024-data/Annual_NLCD_LndCov_2024_CU_C1V1.tif') as n: ncrs, nt = n.crs, n.transform
tr = Transformer.from_crs('EPSG:4326', ncrs, always_xy=True)
A = pd.read_parquet(B + 'out/aqs_sites.parquet')[['site', 'lat', 'lon']].rename(columns={'site': 'id'}); A['src'] = 'aqs'
P = pd.read_csv(B + 'ext/purpleair/sensors.csv'); P = P.rename(columns={'sensor_index': 'id', 'latitude': 'lat', 'longitude': 'lon'})[['id', 'lat', 'lon']]; P['id'] = P['id'].astype(str); P['src'] = 'pa'
Q = pd.concat([A, P], ignore_index=True); Q['x'], Q['y'] = tr.transform(Q.lon.values, Q.lat.values); Q['pc'] = (Q.x - nt.c) / 30.0; Q['pr'] = (nt.f - Q.y) / 30.0
RAD = [100, 250, 500, 1000]; n = 34; yy, xx = np.mgrid[-n:n + 1, -n:n + 1]; dd = np.hypot(yy, xx) * 30.0; MASK = {r: dd <= r for r in RAD}; out = []
for f in sorted(glob.glob(E + 'agg/*.npz')):
    city = os.path.basename(f)[:-4]; a = np.load(f); row0, col0, nr, nc = int(a['row0']), int(a['col0']), int(a['nr']), int(a['nc'])
    r = np.floor(Q.pr.values - row0).astype(int); c = np.floor(Q.pc.values - col0).astype(int); m = (r >= 0) & (r < nr) & (c >= 0) & (c < nc)
    if not m.any(): continue
    b = np.load(E + f'anc/{city}.npz'); core = (b['core'] == 1); cls = a['cls'].astype(np.float32) / 3600.0; F = {'tree': cls[:5].sum(0), 'shrub': cls[5:7].sum(0), 'grass': cls[7]}
    for k in np.where(m)[0]:
        ri, ci = r[k], c[k]
        if not core[ri, ci]: continue
        r0, r1, c0, c1 = max(ri - n, 0), min(ri + n + 1, nr), max(ci - n, 0), min(ci + n + 1, nc); rec = dict(src=Q.src[k], id=Q.id[k], city=city, lat=Q.lat[k], lon=Q.lon[k])
        for R in RAD:
            mk = MASK[R][r0 - ri + n:r1 - ri + n, c0 - ci + n:c1 - ci + n] & core[r0:r1, c0:c1]; den = mk.sum(); rec[f'mapped_{R}'] = den / MASK[R].sum()
            for g, arr in F.items(): rec[f'{g}_{R}'] = arr[r0:r1, c0:c1][mk].sum() / den if den else np.nan
        out.append(rec)
    print(city, int(m.sum()), len(out), flush=True)
O = pd.DataFrame(out).sort_values('mapped_1000', ascending=False).drop_duplicates(['src', 'id']); O.to_parquet(B + 'out/points_veg.parquet'); print(O.groupby('src').agg(n=('id', 'size'), cities=('city', 'nunique'))); print(O.describe().T[['count', 'mean', 'min', 'max']].round(3))
