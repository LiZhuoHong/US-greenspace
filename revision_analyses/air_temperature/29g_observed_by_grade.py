"""Model-free check of the air temperature gradient: the evening traverse measurements themselves, by HOLC grade.

The public Heat Watch evening traverse points (OSF; one folder per city, passed as argv[1]) are joined to the
HOLC-graded census blocks. For each city: mean observed temperature of the points in each grade, and the
difference D - A with a 95% interval from 2,000 bootstrap resamples of blocks within grade (points stay with
their block). Output: out/tables/c34_observed_by_grade.csv
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import glob, os, re, sys, warnings
import numpy as np, pandas as pd, geopandas as gpd
warnings.filterwarnings('ignore')
OSF = sys.argv[1]; ROOT = config.DATA.rstrip('/')
OUT = config.WORK + 'out/tables/'
SRC = dict(asheville='asheville/*', atlanta='atlanta/*', brockton='brockton/*', brooklyn='brooklyn/*', cedar_rapids='cedar_rapids/*', charlotte='charlotte/*', columbus='columbus/*',
           durham='durham/*', jacksonville='jacksonville/*', knoxville='knoxville/*', little_rock='little_rock/*', lynchburg='vfic_lynchburg_richmond/*lynchburg*', manhattan='manhattan/*',
           nashville='nashville/*', oklahoma_city='oklahoma_city/*', omaha='omaha/*', philadelphia='philadelphia/*', san_diego='san_diego/*', san_francisco='san_francisco/*day_1*',
           spokane='spokane/*', toledo='toledo/*')
folders = {re.sub(r'__[A-Z]{2}$', '', f).lower(): f for f in os.listdir(ROOT + '/Redlining_city_tile')}
rng = np.random.default_rng(20261224); rows = []
for c, pat in SRC.items():
    f = sorted(glob.glob(f'{OSF}/{pat}_x/*pm_trav*.shp'))[0]; p = gpd.read_file(f)
    vcol = [k for k in p.columns if k.lower() in ('t_f', 'temp_f')][0]; p['T'] = (p[vcol].astype(float) - 32) * 5 / 9; p = p[(p['T'] > -20) & (p['T'] < 55)][['T', 'geometry']]
    g = gpd.read_file(glob.glob(f'{ROOT}/Redlining_city_tile/{folders[c]}/Census2020/*_block-level-GE-city-level-redline.shp')[0], columns=['grade'])
    g = g[g['grade'].isin(list('ABCD'))].reset_index(drop=True); g['bid'] = np.arange(len(g))
    j = gpd.sjoin(p.to_crs(g.crs), g[['grade', 'bid', 'geometry']], predicate='within', how='inner')
    rec = dict(city=c, n_points=len(p), n_points_graded=len(j))
    blk = j.groupby(['grade', 'bid'])['T'].agg(['sum', 'count']).reset_index()
    for x in 'ABCD':
        b = blk[blk.grade == x]; rec['npt_' + x] = int(b['count'].sum()); rec['nblk_' + x] = len(b); rec['T_' + x] = b['sum'].sum() / b['count'].sum() if len(b) >= 5 else np.nan
    a, d = blk[blk.grade == 'A'], blk[blk.grade == 'D']
    if len(a) >= 5 and len(d) >= 5:
        sa, ca, sd, cd = a['sum'].values, a['count'].values, d['sum'].values, d['count'].values; bs = []
        for _ in range(2000):
            ia = rng.integers(0, len(a), len(a)); idd = rng.integers(0, len(d), len(d)); bs.append(sd[idd].sum() / cd[idd].sum() - sa[ia].sum() / ca[ia].sum())
        rec.update(dT_obs=rec['T_D'] - rec['T_A'], dT_obs_lo=float(np.percentile(bs, 2.5)), dT_obs_hi=float(np.percentile(bs, 97.5)))
    rows.append(rec); print(c, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in rec.items() if k != 'city'}, flush=True)
o = pd.DataFrame(rows); m = pd.read_csv(OUT + 'c34_city_ci.csv')[['city', 'dT', 'dT_lo', 'dT_hi']]; o = o.merge(m, on='city', how='left'); o.to_csv(OUT + 'c34_observed_by_grade.csv', index=False)
d = o.dropna(subset=['dT_obs', 'dT'])
from scipy.stats import spearmanr, pearsonr
print('cities with A and D:', len(d), '| observed D warmer:', int((d.dT_obs > 0).sum()), '| CI excludes 0 (warmer):', int((d.dT_obs_lo > 0).sum()), '(cooler):', int((d.dT_obs_hi < 0).sum()))
print('median observed D-A %.2f (IQR %.2f to %.2f) | predicted %.2f' % (d.dT_obs.median(), d.dT_obs.quantile(.25), d.dT_obs.quantile(.75), d.dT.median()))
print('same sign as predicted:', int((np.sign(d.dT_obs) == np.sign(d.dT)).sum()), '| pearson r %.3f | spearman %.3f | mean abs diff %.2f' % (pearsonr(d.dT_obs, d.dT)[0], spearmanr(d.dT_obs, d.dT)[0], (d.dT_obs - d.dT).abs().mean()))
print(d[['city', 'npt_A', 'npt_D', 'dT_obs', 'dT_obs_lo', 'dT_obs_hi', 'dT']].sort_values('dT', ascending=False).round(2).to_string(index=False))
