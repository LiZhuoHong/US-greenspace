"""Greenspace-associated PM2.5 difference of the blocks (the index of Eq. 11) with the coefficients of different models.
For every block: sum over the eight types of (area of the type within the 1-km buffer, km2) x (coefficient, ug/m3 per km2). The submitted
index used the coefficients of model C; here it is recomputed with the coefficients of the models that include covariates (E), single
groups of covariates (G_*) and the Spatial+ variant (S), and compared across HOLC grades.
Outputs: out/tables/index_by_grade.csv, index_city.csv"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import os, glob, numpy as np, pandas as pd, pyogrio
B = config.WORK; HR = config.DATA + '/Redlining_city_tile/'
PIX = {'pix_2': 'EBF', 'pix_4': 'DBF', 'pix_6': 'ENF', 'pix_8': 'DNF', 'pix_10': 'MF', 'pix_12': 'ES', 'pix_13': 'DS', 'pix_14': 'Grass'}; GRP = {'tree': ['EBF', 'DBF', 'ENF', 'DNF', 'MF'], 'shrub': ['ES', 'DS'], 'grass': ['Grass']}
SUB = pd.read_csv(config.DATA + '/beta_PM25/betas_ALL_cities.csv'); rows = []; city_rows = []
for f in sorted(glob.glob(B + 'out/models/*_betas.csv')):
    city = os.path.basename(f)[:-10]; b = pd.read_csv(f); b = b[b.resp == 'pm25']; g = glob.glob(HR + f'{city}/Census2020/*_block-level-GE-city-level-redline.shp')
    if not g: continue
    d = pyogrio.read_dataframe(g[0], read_geometry=False); d = d[d.grade.isin(list('ABCD')) & (d.row_pop_to.fillna(0) > 0)].copy()
    if not len(d) or 'pix_4' not in d: continue
    w = d.row_pop_to.astype(float).values; s = SUB[SUB.city == city].set_index('type').beta_per_km2 * 0.1; rec = dict(city=city)
    models = {'submitted': s}; models.update({m: x.set_index('term').beta for m, x in b[b.model.isin(['C', 'E', 'S', 'G_traffic', 'G_industry', 'G_built', 'G_people', 'G_physical'])].groupby('model')})
    for m, be in models.items():
        idx = sum(d[p].fillna(0).astype(float).values * 0.36e-6 * be.get(t, 0.0) for p, t in PIX.items()); d['i_' + m] = idx
        for gn, tt in GRP.items(): d[f'i_{m}_{gn}'] = sum(d[p].fillna(0).astype(float).values * 0.36e-6 * be.get(t, 0.0) for p, t in PIX.items() if t in tt)
    for gr, x in d.groupby('grade'):
        r = dict(city=city, grade=gr, pop=float(x.row_pop_to.sum()), blocks=len(x))
        for c in [c for c in d if c.startswith('i_')]: r[c] = float(np.average(x[c], weights=x.row_pop_to))
        rows.append(r)
    for m in models:
        if m != 'submitted': rec['r_' + m] = float(np.corrcoef(d.i_submitted, d['i_' + m])[0, 1]) if d['i_' + m].std() > 0 else np.nan
        rec['mean_' + m] = float(np.average(d['i_' + m], weights=w)); rec['sd_' + m] = float(d['i_' + m].std())
    city_rows.append(rec)
G = pd.DataFrame(rows); G.to_csv(B + 'out/tables/index_by_grade_city.csv', index=False); Cc = pd.DataFrame(city_rows); Cc.to_csv(B + 'out/tables/index_city.csv', index=False)
ms = [c[2:] for c in G if c.startswith('i_') and c.count('_') == 1 or c in ('i_G_traffic', 'i_G_industry', 'i_G_built', 'i_G_people', 'i_G_physical')]
R = []
for m in ms:
    c = 'i_' + m; r = dict(model=m)
    for gr in 'ABCD': x = G[G.grade == gr]; r[gr] = float(np.average(x[c], weights=x['pop']))
    p = G.pivot(index='city', columns='grade', values=c).dropna(subset=['A', 'D']); r['cities_A_and_D'] = len(p); r['share_A_lower_than_D'] = float((p.A < p.D).mean()); r['median_D_minus_A'] = float((p.D - p.A).median())
    for gn in GRP:
        cc = f'i_{m}_{gn}'
        if cc in G: r['all_' + gn] = float(np.average(G[cc], weights=G['pop']))
    R.append(r)
T = pd.DataFrame(R); T.to_csv(B + 'out/tables/index_by_grade.csv', index=False); print(T.round(4).to_string()); print(Cc[[c for c in Cc if c.startswith('r_')]].describe().round(3).T[['count', '25%', '50%', '75%']])
