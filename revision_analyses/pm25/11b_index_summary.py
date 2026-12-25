"""Summary of the block index by HOLC grade (run after 11_index.py).  Two samples: all cities (submitted coefficients and their refit),
and the cities with at least 50 cells, in which the models with covariates were fitted (all models on the same cities)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import numpy as np, pandas as pd, warnings; warnings.simplefilter('ignore')
B = config.WORK
G = pd.read_csv(B + 'out/tables/index_by_grade_city.csv'); n = pd.read_csv(B + 'out/tables/model_increment_city.csv').set_index('city').n; G['n_cells'] = G.city.map(n)
MS = ['submitted', 'C', 'E', 'S', 'G_traffic', 'G_industry', 'G_built', 'G_people', 'G_physical']; R = []
for sample, g in (('all cities', G), ('cities with at least 50 cells', G[G.n_cells >= 50])):
    for m in MS:
        c = 'i_' + m; x = g.dropna(subset=[c])
        if sample == 'all cities' and m not in ('submitted', 'C'): continue
        r = dict(sample=sample, model=m, cities=x.city.nunique(), residents=x['pop'].sum())
        for gr in 'ABCD': y = x[x.grade == gr]; r[gr] = float(np.average(y[c], weights=y['pop']))
        p = x.pivot(index='city', columns='grade', values=c).dropna(subset=['A', 'D']); r['cities_A_and_D'] = len(p); r['share_A_lower_than_D'] = float((p.A < p.D).mean()); r['median_D_minus_A'] = float((p.D - p.A).median()); r['median_A'] = float(p.A.median()); r['median_D'] = float(p.D.median())
        pc = x.pivot(index='city', columns='grade', values=c); r['ordered_A_to_D'] = float(((pc.A < pc.B) & (pc.B < pc.C) & (pc.C < pc.D)).sum() / pc.dropna().shape[0])
        for gn in ('tree', 'shrub', 'grass'):
            ct = x.groupby('city').apply(lambda d: np.average(d[f'i_{m}_{gn}'], weights=d['pop'])); r['city_median_' + gn] = float(ct.median()); r['city_share_neg_' + gn] = float((ct < 0).mean())
        R.append(r)
T = pd.DataFrame(R); T.to_csv(B + 'out/tables/index_by_grade.csv', index=False); print(T.round(3).to_string())
