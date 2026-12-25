"""Master table of the 1-km PM2.5 grid cells used in the submitted analysis (212 cities).

Reads the per-city tables of the submitted analysis (PM25/City_stats_csv: PM2.5 value and pixel counts of the eight
greenspace types per cell) and georeferences each cell with the city PM2.5 raster (<city>_pm25.tif), whose rows and
columns are the row/col of the table. PM2.5 is multiplied by the scale factor stored in the raster (0.1).
Output: out/cells.parquet (one row per cell: city, row, col, lon, lat, bounds, pm25, cover fractions).
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import glob, os, numpy as np, pandas as pd, rasterio
HR = config.DATA
OUT = config.WORK + 'out/'
T = ['EBF', 'DBF', 'ENF', 'DNF', 'MF', 'ES', 'DS', 'Grass']
rows = []; chk = []
for f in sorted(glob.glob(HR + '/PM25/City_stats_csv/*_stats.csv')):
    c = os.path.basename(f)[:-10]; d = pd.read_csv(f)
    with rasterio.open(f'{HR}/Redlining_city_tile/{c}/{c}_pm25.tif') as s:
        a = s.read(1).astype(float); tr = s.transform; sc = s.scales[0]
    d = d[(d.row < a.shape[0]) & (d.col < a.shape[1])].copy()
    ras = a[d.row.values, d.col.values]; chk.append((c, len(d), float(np.nanmax(np.abs(ras - d.pm25.values))) if len(d) else np.nan, a.shape, sc))
    d['pm25_raw'] = d.pm25; d['pm25'] = d.pm25 * sc
    d['west'] = tr.c + d.col * tr.a; d['east'] = d.west + tr.a; d['north'] = tr.f + d.row * tr.e; d['south'] = d.north + tr.e
    d['lon'] = (d.west + d.east) / 2; d['lat'] = (d.north + d.south) / 2
    for t in T: d['f_' + t] = d[t + '_count'] / d.total_pixels
    d['f_tree'] = d[['f_' + t for t in T[:5]]].sum(1); d['f_shrub'] = d[['f_ES', 'f_DS']].sum(1); d['f_grass'] = d['f_Grass']
    # area of the cell in km2 (for cover -> km2) and area of each type in km2 as used in the submitted script (0.36 m2 per pixel)
    for t in T: d['km2_' + t] = d[t + '_count'] * 0.36e-6
    rows.append(d)
D = pd.concat(rows, ignore_index=True); D.to_parquet(OUT + 'cells.parquet')
C = pd.DataFrame(chk, columns=['city', 'n', 'maxdiff', 'shape', 'scale']); print(C.maxdiff.describe()); print('scale values', C.scale.unique())
print('cities', D.city.nunique(), 'cells', len(D), 'pm25 range', D.pm25.min(), D.pm25.max(), 'median', D.pm25.median())
print(D.groupby('city').size().describe()); print('total_pixels', D.total_pixels.describe())
print(D[D.city == 'Denver__CO'].pm25.describe())
