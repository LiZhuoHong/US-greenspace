"""Predicted air temperature and vegetation cooling effect by HOLC grade, all cities of the temperature folder.

Reads:
  <temperature folder>/<city>_predicted_temperature_pm.tif    band 1 posterior mean (deg C), band 2 posterior sd
  <temperature folder>/<city>_causal_effects_pm.tif           8 bands, classes 2,4,6,8,10,12,13,14 (deg C vs no greenspace)
  Redlining_city_tile/<City>/Census2020/*_block-level-GE-city-level-redline.shp   (grade per block)
Writes out/tables/c34_cooling_by_grade.csv (one row per city x grade) and c34_cooling_city.csv (one row per city).
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import glob
import os
import re
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize

ROOT = config.DATA.rstrip('/')
TEMP = config.TEMP
OUT = config.WORK + 'out/tables'
CLASSES = [2, 4, 6, 8, 10, 12, 13, 14]
NAMES = ['EBL', 'DBL', 'ENL', 'DNL', 'Mix', 'ES', 'DS', 'Grass']
GROUP = {'tree': [0, 1, 2, 3, 4], 'shrub': [5, 6], 'grass': [7]}
G = ['A', 'B', 'C', 'D']

folders = {re.sub(r'__[A-Z]{2}$', '', f).lower(): f for f in os.listdir(ROOT + '/Redlining_city_tile')
           if os.path.isdir(ROOT + '/Redlining_city_tile/' + f)}
cities = sorted(os.path.basename(f).replace('_predicted_temperature_pm.tif', '')
                for f in glob.glob(TEMP + '/*_predicted_temperature_pm.tif'))
rows, crow = [], []
for c in cities:
    fol = folders.get(c)
    if fol is None:
        print(c, 'NO FOLDER', flush=True)
        continue
    shp = glob.glob(f'{ROOT}/Redlining_city_tile/{fol}/Census2020/*_block-level-GE-city-level-redline.shp')
    if not shp:
        print(c, 'NO SHP', flush=True)
        continue
    g = gpd.read_file(shp[0], columns=['grade', 'row_pop_to'])
    g = g[g['grade'].isin(G)]
    with rasterio.open(f'{TEMP}/{c}_predicted_temperature_pm.tif') as s:
        T = s.read(1).astype('float64')
        SD = s.read(2).astype('float64')
        tr, shape, crs = s.transform, s.shape, s.crs
    with rasterio.open(f'{TEMP}/{c}_causal_effects_pm.tif') as s:
        E = s.read().astype('float64')
        active = [s.tags(b + 1).get('active') == 'True' for b in range(s.count)]
    g = g.to_crs(crs)
    code = rasterize(((geom, G.index(gr) + 1) for geom, gr in zip(g.geometry, g['grade'])), out_shape=shape,
                     transform=tr, fill=0, dtype='uint8')
    ok = np.isfinite(T) & np.isfinite(E).all(0)
    tot = E.sum(0)
    grp = {k: E[v].sum(0) for k, v in GROUP.items()}
    n_valid = int(ok.sum())
    rec = {'city': c, 'folder': fol, 'n_valid_px': n_valid, 'n_graded_px': int((ok & (code > 0)).sum()),
           'frac_graded_covered': float((ok & (code > 0)).sum() / max((code > 0).sum(), 1)),
           'active': '+'.join(n for n, a in zip(NAMES, active) if a), 'n_active': int(sum(active)),
           'T_all': float(T[ok].mean()), 'cool_all': float(tot[ok].mean())}
    for i, gr in enumerate(G):
        m = ok & (code == i + 1)
        n = int(m.sum())
        r = {'city': c, 'grade': gr, 'n_px': n, 'n_blocks': int((g['grade'] == gr).sum())}
        if n >= 30:
            r.update(T_mean=T[m].mean(), T_med=np.median(T[m]), T_sd_post=SD[m].mean(), cool_mean=tot[m].mean(),
                     cool_med=np.median(tot[m]), cool_p10=np.percentile(tot[m], 10), cool_p90=np.percentile(tot[m], 90),
                     **{'cool_' + k: v[m].mean() for k, v in grp.items()},
                     **{'e_' + nm: E[j][m].mean() for j, nm in enumerate(NAMES)})
        rows.append(r)
        rec['n_' + gr] = n
        rec['T_' + gr] = r.get('T_mean', np.nan)
        rec['cool_' + gr] = r.get('cool_mean', np.nan)
        rec['tree_' + gr] = r.get('cool_tree', np.nan)
    rec['dT_DA'] = rec['T_D'] - rec['T_A']
    rec['dcool_DA'] = rec['cool_D'] - rec['cool_A']          # effects are negative: positive = less cooling in D
    crow.append(rec)
    print(c, fol, 'graded px', rec['n_graded_px'], 'cover %.2f' % rec['frac_graded_covered'], '| T A-D',
          ' '.join('%.2f' % rec['T_' + x] for x in G), '| cool A-D', ' '.join('%.2f' % rec['cool_' + x] for x in G),
          '| active', rec['active'], flush=True)

pd.DataFrame(rows).to_csv(OUT + '/c34_cooling_by_grade.csv', index=False)
pd.DataFrame(crow).to_csv(OUT + '/c34_cooling_city.csv', index=False)
print('done', len(crow), 'cities')
