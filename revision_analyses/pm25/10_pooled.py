"""Pooled analysis of all 1-km cells with city fixed effects (Supplementary Note 8).
(1) within-city correlation of tree, shrub and grass cover with every covariate (how vegetation is tied to the geography of development);
(2) coefficient of tree / shrub / grass cover on PM2.5 as groups of covariates are added, with and without city-specific trend surfaces;
(3) share of the within-city variance of PM2.5 accounted for by vegetation, by the covariates, and by both.
Standard errors are clustered by city.  Outputs: out/cells_all.parquet, out/tables/pooled_*.csv"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import os, sys, importlib.util, numpy as np, pandas as pd, statsmodels.api as sm
B = config.WORK; os.makedirs(B + 'out/tables', exist_ok=True)
sp = importlib.util.spec_from_file_location('m07', os.path.join(os.path.dirname(os.path.abspath(__file__)), '07_models.py')); sys.argv = sys.argv[:1]; m07 = importlib.util.module_from_spec(sp); sp.loader.exec_module(m07)
COV, ALLC = m07.COV, m07.ALLC
if os.path.exists(B + 'out/cells_all.parquet'): D = pd.read_parquet(B + 'out/cells_all.parquet')
else:
    fr = []
    for c in [l.strip() for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cities.txt'))]:
        if not os.path.exists(B + f'out/cov/{c}.parquet'): print('no covariates', c); continue
        d = m07.load(c); d = d[(d.pm25_raw >= 1) & (d.pm25_raw <= 1000)]
        if len(d) >= 50: fr.append(d)
    D = pd.concat(fr, ignore_index=True); D.to_parquet(B + 'out/cells_all.parquet')
print('cells', len(D), 'cities', D.city.nunique())
for g in ('tree', 'shrub', 'grass'): D[g] = D['f_' + g] * 100
D['veg'] = D.tree + D.shrub + D.grass; VEG = ['tree', 'shrub', 'grass']
X = D[ALLC].copy(); X = X.fillna(D.groupby('city')[ALLC].transform('median')).fillna(X.median()); D[ALLC] = X
dm = lambda cols: D[cols] - D.groupby('city')[cols].transform('mean')
W = dm(['pm25'] + VEG + ['veg'] + ALLC); Wz = W / W.std()

# (1) within-city correlations
R = []
for c in ALLC + ['pm25']:
    per = D.groupby('city').apply(lambda g: pd.Series({v: np.corrcoef(g[v], g[c])[0, 1] if g[c].std() > 0 and g[v].std() > 0 else np.nan for v in VEG}), include_groups=False)
    R.append(dict(covariate=c, group=next((k for k, v in COV.items() if c in v), 'outcome'), **{f'r_{v}_pooled': np.corrcoef(W[v], W[c])[0, 1] for v in VEG}, **{f'r_{v}_median': per[v].median() for v in VEG}, **{f'share_neg_{v}': (per[v] < 0).mean() for v in VEG}))
T = pd.DataFrame(R); T.to_csv(B + 'out/tables/pooled_correlations.csv', index=False); print(T.round(2).to_string())

# city-specific quadratic trend surfaces removed from every variable (Frisch-Waugh)
def detrend(cols):
    out = np.empty((len(D), len(cols)))
    for c, ix in D.groupby('city').indices.items():
        g = D.iloc[ix]; r = (g.row - g.row.mean()) / max(g.row.std(), 1e-9); k = (g.col - g.col.mean()) / max(g.col.std(), 1e-9); P = np.column_stack([np.ones(len(g)), r, k, r * r, k * k, r * k]); Y = g[cols].values.astype(float); out[ix] = Y - P @ np.linalg.lstsq(P, Y, rcond=None)[0]
    return pd.DataFrame(out, columns=cols, index=D.index)
Wt = detrend(['pm25'] + VEG + ALLC)

# (2) coefficients as covariates are added
def ols(Wm, xs): return sm.OLS(Wm['pm25'], Wm[xs]).fit(cov_type='cluster', cov_kwds={'groups': D.city.values})
steps = [('vegetation only', [])]; acc = []
for g, cc in COV.items(): acc = acc + cc; steps.append(('+ ' + g, list(acc)))
for g, cc in COV.items(): steps.append(('only ' + g, list(cc)))
R = []
for trend, Wm in (('city fixed effects', W), ('city fixed effects and city-specific trend surface', Wt)):
    for nm, cc in steps:
        m = ols(Wm, VEG + cc)
        for v in VEG: R.append(dict(control=trend, step=nm, term=v, coef_per10pt=m.params[v] * 10, lo=m.conf_int().loc[v, 0] * 10, hi=m.conf_int().loc[v, 1] * 10, p=m.pvalues[v], r2_within=m.rsquared, n=len(D), n_cov=len(cc)))
    m = ols(Wm, VEG + ALLC); sdx = Wm[ALLC].std(); sdy = Wm['pm25'].std()
    for c in ALLC: R.append(dict(control=trend, step='covariate in the full model (per s.d.)', term=c, coef_per10pt=m.params[c] * sdx[c], lo=m.conf_int().loc[c, 0] * sdx[c], hi=m.conf_int().loc[c, 1] * sdx[c], p=m.pvalues[c], r2_within=m.rsquared, n=len(D), n_cov=len(ALLC)))
T2 = pd.DataFrame(R); T2.to_csv(B + 'out/tables/pooled_coefficients.csv', index=False); print(T2[T2.term.isin(VEG)].round(4).to_string())

# (3) variance accounted for within cities
R = []
for trend, Wm in (('city fixed effects', W), ('city fixed effects and city-specific trend surface', Wt)):
    r2 = lambda xs: sm.OLS(Wm['pm25'], Wm[xs]).fit().rsquared
    a, b, ab = r2(VEG), r2(ALLC), r2(VEG + ALLC); R.append(dict(control=trend, r2_veg=a, r2_cov=b, r2_both=ab, unique_veg=ab - b, unique_cov=ab - a, shared=a + b - ab, sd_pm25_within=float(Wm['pm25'].std())))
    for g, cc in COV.items(): R[-1]['r2_' + g] = r2(cc)
T3 = pd.DataFrame(R); T3.to_csv(B + 'out/tables/pooled_variance.csv', index=False); print(T3.round(4).T.to_string())
tot = D.pm25.var(); print('share of the total variance of PM2.5 that is between cities: %.3f; within-city s.d. %.2f ug/m3; overall mean %.2f' % (1 - W.pm25.var() / tot, W.pm25.std(), D.pm25.mean()))
