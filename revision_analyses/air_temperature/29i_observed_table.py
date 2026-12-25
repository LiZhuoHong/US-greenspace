"""Rows of the table of measured evening air temperature by HOLC grade (from 29g) -> out/tables/c34_observed_rows.tex"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import pandas as pd, numpy as np
OUT = config.WORK + 'out/tables/'
ST = {"asheville": "NC", "atlanta": "GA", "brockton": "MA", "brooklyn": "NY", "cedar_rapids": "IA", "charlotte": "NC", "columbus": "OH", "durham": "NC", "jacksonville": "FL", "knoxville": "TN",
      "little_rock": "AR", "lynchburg": "VA", "manhattan": "NY", "nashville": "TN", "oklahoma_city": "OK", "omaha": "NE", "philadelphia": "PA", "san_diego": "CA", "san_francisco": "CA", "spokane": "WA", "toledo": "OH"}
o = pd.read_csv(OUT + 'c34_observed_by_grade.csv').sort_values('dT', ascending=False, na_position='last')
def f(v): return '--' if pd.isna(v) else (f'{v:.2f}' if round(v, 2) >= 0 else f'$-${abs(v):.2f}')
L = []
for _, r in o.iterrows():
    ci = '--' if pd.isna(r.dT_obs) else f'{f(r.dT_obs)} ({f(r.dT_obs_lo)}, {f(r.dT_obs_hi)})'
    L.append(' & '.join([r.city.replace('_', ' ').title() + ', ' + ST[r.city], f'{int(r.n_points_graded):,}'.replace(',', '{,}')] + [f(r['T_' + g]) for g in 'ABCD'] + [ci, f(r.dT)]) + r' \\')
open(OUT + 'c34_observed_rows.tex', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
print('points', o.n_points.sum(), 'graded', o.n_points_graded.sum())
