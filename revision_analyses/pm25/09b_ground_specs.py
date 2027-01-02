"""Measured PM2.5 against tree cover around the EPA monitors (Supplementary Table 21b; out/tables/ground_specs.csv).
Regression with city fixed effects in the cities with at least two and with at least five monitors; the cover of shrubs and grass is included,
every monitor has the same weight, and the standard errors are clustered by city."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import numpy as np, pandas as pd
from scipy import stats as st
B = config.WORK

def _fit(q, rad, minn, ycol='obs'):
    v = [f'tree_{rad}', f'shrub_{rad}', f'grass_{rad}']; cols = [ycol] + v; q = q[q[f'mapped_{min(rad, 500)}'] > 0.8].dropna(subset=cols); q = q[q.groupby('city')[ycol].transform('size') >= minn]
    W = q.assign(**{c: q[c] * 100 for c in v})[cols].values.astype(float); g = pd.factorize(q.city)[0]
    for k in np.unique(g): m = g == k; W[m] -= W[m].mean(0)
    y, X = W[:, 0], W[:, 1:]; G = len(np.unique(g)); XtX = X.T @ X; b = np.linalg.solve(XtX, X.T @ y); e = y - X @ b; S = np.zeros_like(XtX)
    for k in np.unique(g): m = g == k; s = X[m].T @ e[m]; S += np.outer(s, s)
    Vb = np.linalg.solve(XtX, np.linalg.solve(XtX, S).T) * G / (G - 1); se = np.sqrt(np.diag(Vb)); tq = st.t.ppf(0.975, G - 1)      # standard errors clustered by city
    return [dict(term=t, n=len(q), cities=G, coef_per10pt=b[i] * 10, lo=(b[i] - tq * se[i]) * 10, hi=(b[i] + tq * se[i]) * 10, p=2 * st.t.sf(abs(b[i] / se[i]), G - 1)) for i, t in enumerate(('tree', 'shrub', 'grass'))]

Q = pd.read_parquet(B + 'out/ground_points.parquet'); Q = Q[(Q.src == 'aqs') & Q.city.notna()]
T = pd.DataFrame([dict(min_monitors=m, radius=rad, **x) for m in (2, 5) for rad in (100, 250, 500, 1000) for x in _fit(Q, rad, m)]); T.to_csv(B + 'out/tables/ground_specs.csv', index=False)
print(T.round(3).to_string(index=False))
