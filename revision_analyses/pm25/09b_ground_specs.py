"""Measured PM2.5 against tree cover around monitors and sensors (out/tables/ground_specs.csv, ground_city_slopes.csv, ground_two_cities.csv).
Regressions with city fixed effects, monitors and sensors weighted equally or cities weighted equally, without and with covariates
for roads, industrial land and elevation, and a random-effects summary of the slopes estimated city by city
(cities with at least 10 monitors or sensors). Los Angeles and Oakland, where tree cover follows elevation, are analysed separately."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import numpy as np, pandas as pd
from scipy import stats as st
B = config.WORK
COVG = ['hwy_km_5x5', 'art_km', 'loc_km', 'osm_industrial_5x5', 'elev']
SEP = ['Los_Angeles__CA', 'Oakland__CA']
def _fit(q, rad, cov, cw, minn, ycol='obs'):
    v = [f'tree_{rad}', f'shrub_{rad}', f'grass_{rad}']; cols = [ycol] + v + (COVG if cov else []); q = q[q[f'mapped_{min(rad, 500)}'] > 0.8].dropna(subset=cols); q = q[q.groupby('city')[ycol].transform('size') >= minn]
    if q.city.nunique() < 3: return None
    W = q.assign(**{c: q[c] * 100 for c in v})[cols].values.astype(float); g = pd.factorize(q.city)[0]
    for k in np.unique(g): m = g == k; W[m] -= W[m].mean(0)
    y, X = W[:, 0], W[:, 1:]; w = (1 / q.groupby('city')[ycol].transform('size').values) if cw else np.ones(len(q)); G = len(np.unique(g))
    XtWX = X.T @ (X * w[:, None]); b = np.linalg.solve(XtWX, X.T @ (w * y)); e = y - X @ b; S = np.zeros_like(XtWX)
    for k in np.unique(g): m = g == k; s = X[m].T @ (w[m] * e[m]); S += np.outer(s, s)
    Vb = np.linalg.solve(XtWX, np.linalg.solve(XtWX, S).T) * G / (G - 1); se = np.sqrt(np.diag(Vb)); tq = st.t.ppf(0.975, G - 1)      # standard errors clustered by city
    return [dict(term=t, n=len(q), cities=G, coef_per10pt=b[i] * 10, lo=(b[i] - tq * se[i]) * 10, hi=(b[i] + tq * se[i]) * 10, p=2 * st.t.sf(abs(b[i] / se[i]), G - 1)) for i, t in enumerate(('tree', 'shrub', 'grass'))]
def _ols(d, ycol, xs):
    Z = np.c_[np.ones(len(d)), d[xs].values.astype(float)]; bb = np.linalg.lstsq(Z, d[ycol].values, rcond=None)[0]; e = d[ycol].values - Z @ bb; s2 = (e @ e) / max(len(d) - Z.shape[1], 1); return bb[1], np.sqrt(s2 * np.linalg.pinv(Z.T @ Z)[1, 1])
def _city_slopes(q, rad, ycol, minn=10):
    v = [f'tree_{rad}', f'shrub_{rad}', f'grass_{rad}']; q = q[q[f'mapped_{min(rad, 500)}'] > 0.8].dropna(subset=[ycol] + v); q = q.assign(**{c: q[c] * 100 for c in v}); R = []
    for c, d in q.groupby('city'):
        if len(d) < minn or d[v[0]].std() == 0: continue
        b, se = _ols(d, ycol, v); R.append(dict(city=c, n=len(d), slope=b * 10, se=se * 10, r_tree_elev=np.corrcoef(d[v[0]], d.elev.fillna(d.elev.mean()))[0, 1] if d.elev.notna().sum() > 3 else np.nan, separate=c in SEP))
    return pd.DataFrame(R)
def _meta(R):
    w = 1 / R.se ** 2; bf = (w * R.slope).sum() / w.sum(); Qs = (w * (R.slope - bf) ** 2).sum(); k = len(R); tau2 = max(0.0, (Qs - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())); wr = 1 / (R.se ** 2 + tau2); br = (wr * R.slope).sum() / wr.sum(); ser = np.sqrt(1 / wr.sum())
    return dict(cities=k, n=int(R.n.sum()), coef_per10pt=br, lo=br - 1.96 * ser, hi=br + 1.96 * ser, share_negative=(R.slope < 0).mean(), n_negative=int((R.slope < 0).sum()), median_slope=R.slope.median(), p_sign=st.binomtest(int((R.slope < 0).sum()), k, 0.5).pvalue, tau=np.sqrt(tau2))
Q = pd.read_parquet(B + 'out/ground_points.parquet'); Q = Q[Q.city.notna()].copy(); M = Q[~Q.city.isin(SEP)]; R = []; CS = []
SPECS = [('monitors and sensors weighted equally', False, False), ('monitors and sensors weighted equally, with covariates', True, False), ('cities weighted equally', False, True), ('cities weighted equally, with covariates', True, True)]
for src, q, qa in (('both', M, Q), ('pa', M[M.src == 'pa'], Q[Q.src == 'pa']), ('aqs', M[M.src == 'aqs'], Q[Q.src == 'aqs'])):
    for rad in (100, 250, 500, 1000):
        for ycol, ynm in (('obs', 'measured'), ('pm25', 'product at the same sites')):
            for nm, cov, cw in SPECS:
                o = _fit(q, rad, cov, cw, 5, ycol)
                if o: R += [dict(src=src, radius=rad, outcome=ynm, spec=nm, **x) for x in o]
            if src != 'aqs':
                cs = _city_slopes(qa, rad, ycol); CS.append(cs.assign(src=src, radius=rad, outcome=ynm)); cm = cs[~cs.separate]
                if len(cm) >= 5: R.append(dict(src=src, radius=rad, outcome=ynm, spec='city-by-city slopes, random-effects mean', term='tree', **_meta(cm)))
T = pd.DataFrame(R); T.to_csv(B + 'out/tables/ground_specs.csv', index=False); pd.concat(CS).to_csv(B + 'out/tables/ground_city_slopes.csv', index=False)
# the two cities analysed separately
R2 = []
for c in SEP:
    for rad in (100, 250, 500, 1000):
        v = [f'tree_{rad}', f'shrub_{rad}', f'grass_{rad}']; d = Q[(Q.city == c) & (Q[f'mapped_{min(rad, 500)}'] > 0.8)].dropna(subset=['obs', 'elev'] + v); d = d.assign(**{k: d[k] * 100 for k in v}); dp = d.dropna(subset=['pm25'])
        b0, s0 = _ols(d, 'obs', v); b1, s1 = _ols(d, 'obs', v + ['elev']); bp, sp = _ols(dp, 'pm25', v)
        R2.append(dict(city=c, radius=rad, n=len(d), obs_mean=d.obs.mean(), slope=b0 * 10, se=s0 * 10, slope_elev=b1 * 10, se_elev=s1 * 10, slope_product=bp * 10, se_product=sp * 10, r_tree_elev=np.corrcoef(d[v[0]], d.elev)[0, 1], r_obs_elev=np.corrcoef(d.obs, d.elev)[0, 1], elev_min=d.elev.min(), elev_max=d.elev.max()))
T2 = pd.DataFrame(R2); T2.to_csv(B + 'out/tables/ground_two_cities.csv', index=False)
pd.set_option('display.width', 250)
print('points in cities', len(Q), '| analysed together', len(M), '| share of the two cities among PurpleAir sensors %.3f' % Q[Q.src == 'pa'].city.isin(SEP).mean())
print(T[(T.term == 'tree') & (T.src != 'aqs')][['src', 'radius', 'outcome', 'spec', 'n', 'cities', 'coef_per10pt', 'lo', 'hi', 'p', 'n_negative', 'p_sign']].round(3).to_string(index=False))
print(T[(T.term == 'tree') & (T.src == 'aqs') & (T.radius == 1000)][['outcome', 'spec', 'n', 'cities', 'coef_per10pt', 'lo', 'hi', 'p']].round(3).to_string(index=False))
print(T[(T.term != 'tree') & (T.src == 'both') & (T.outcome == 'measured') & (T.radius.isin([100, 1000]))][['radius', 'spec', 'term', 'coef_per10pt', 'lo', 'hi', 'p']].round(3).to_string(index=False))
print(T2.round(3).to_string(index=False))
