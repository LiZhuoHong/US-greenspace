"""Block-level version of 29_cooling_by_grade.py with bootstrap intervals (blocks resampled within grade).
Writes out/tables/c34_blocks.csv (block means), c34_city_ci.csv (city x grade means and D-A with 95% intervals)."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import glob, os, re
import geopandas as gpd, numpy as np, pandas as pd, rasterio
from rasterio.features import rasterize
ROOT = config.DATA.rstrip('/'); TEMP = config.TEMP
OUT = config.WORK + 'out/tables'
G = ['A', 'B', 'C', 'D']; TREE, SHRUB, GRASS = [0, 1, 2, 3, 4], [5, 6], [7]
PIX = ['pix_2', 'pix_4', 'pix_6', 'pix_8', 'pix_10', 'pix_12', 'pix_13', 'pix_14']
rng = np.random.default_rng(20261224)
folders = {re.sub(r'__[A-Z]{2}$', '', f).lower(): f for f in os.listdir(ROOT + '/Redlining_city_tile')}
cities = sorted(os.path.basename(f).replace('_predicted_temperature_pm.tif', '') for f in glob.glob(TEMP + '/*_predicted_temperature_pm.tif'))
B, R = [], []
def wmean(v, w): return float(np.sum(v * w) / np.sum(w))
for c in cities:
    fol = folders[c]
    g = gpd.read_file(glob.glob(f'{ROOT}/Redlining_city_tile/{fol}/Census2020/*_block-level-GE-city-level-redline.shp')[0],
                      columns=['grade', 'row_pop_to', 'pix_total'] + PIX)
    g = g[g['grade'].isin(G)].reset_index(drop=True)
    with rasterio.open(f'{TEMP}/{c}_predicted_temperature_pm.tif') as s:
        T = s.read(1).astype('float64'); tr, shape, crs = s.transform, s.shape, s.crs
    with rasterio.open(f'{TEMP}/{c}_causal_effects_pm.tif') as s:
        E = s.read().astype('float64')
    g = g.to_crs(crs)
    idx = rasterize(((geom, i + 1) for i, geom in enumerate(g.geometry)), out_shape=shape, transform=tr, fill=0, dtype='int32')
    ok = np.isfinite(T) & np.isfinite(E).all(0) & (idx > 0)
    ii = idx[ok]; n = np.bincount(ii, minlength=len(g) + 1)[1:]
    def bm(a): return np.bincount(ii, weights=a[ok], minlength=len(g) + 1)[1:] / np.where(n > 0, n, np.nan)
    d = pd.DataFrame({'city': c, 'grade': g['grade'].values, 'pop': g['row_pop_to'].values, 'n_px': n, 'T': bm(T), 'cool': bm(E.sum(0)),
                      'cool_tree': bm(E[TREE].sum(0)), 'cool_shrub': bm(E[SHRUB].sum(0)), 'cool_grass': bm(E[GRASS].sum(0)),
                      'tree_cover': 100 * g[PIX[:5]].sum(1).values / g['pix_total'].replace(0, np.nan).values,
                      'veg_cover': 100 * g[PIX].sum(1).values / g['pix_total'].replace(0, np.nan).values})
    d = d[d.n_px > 0]; B.append(d)
    rec = {'city': c}
    sub = {x: d[d.grade == x] for x in G}
    for x in G:
        s_ = sub[x]; rec['nblk_' + x] = len(s_)
        for v in ('T', 'cool', 'cool_tree', 'cool_shrub', 'cool_grass'):
            rec[f'{v}_{x}'] = wmean(s_[v].values, s_.n_px.values) if len(s_) >= 5 else np.nan
        rec['treecov_' + x] = float(np.nanmean(s_.tree_cover)) if len(s_) >= 5 else np.nan
    if len(sub['A']) >= 5 and len(sub['D']) >= 5:
        for v in ('T', 'cool'):
            a, dd = sub['A'], sub['D']; bs = []
            for _ in range(2000):
                ia = rng.integers(0, len(a), len(a)); idd = rng.integers(0, len(dd), len(dd))
                bs.append(wmean(dd[v].values[idd], dd.n_px.values[idd]) - wmean(a[v].values[ia], a.n_px.values[ia]))
            rec[f'd{v}'] = rec[f'{v}_D'] - rec[f'{v}_A']; rec[f'd{v}_lo'], rec[f'd{v}_hi'] = np.percentile(bs, [2.5, 97.5])
        rec['dtreecov'] = rec['treecov_D'] - rec['treecov_A']
    R.append(rec); print(c, {k: round(v, 2) for k, v in rec.items() if k.startswith('d')}, flush=True)
pd.concat(B).to_csv(OUT + '/c34_blocks.csv', index=False); pd.DataFrame(R).to_csv(OUT + '/c34_city_ci.csv', index=False); print('done')
