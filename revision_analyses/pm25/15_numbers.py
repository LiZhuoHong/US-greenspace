"""Numbers quoted in Supplementary Note 8, and the LaTeX rows of the per-city table."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import numpy as np, pandas as pd, os
B = config.WORK
F = pd.read_csv(B + 'out/fits_all.csv'); Bt = pd.read_csv(B + 'out/betas_all.csv'); I = pd.read_csv(B + 'out/tables/model_increment_city.csv'); C = pd.read_parquet(B + 'out/cells.parquet'); C = C[(C.pm25_raw >= 1) & (C.pm25_raw <= 1000)]
q = lambda s, d=3: ('%%.%df (%%.%df to %%.%df)' % (d, d, d)) % (s.median(), s.quantile(.25), s.quantile(.75))
print('== cells', len(C), 'cities', C.city.nunique(), '| PM2.5 mean %.2f, 1st-99th pct %.1f-%.1f, min %.1f max %.1f' % (C.pm25.mean(), C.pm25.quantile(.01), C.pm25.quantile(.99), C.pm25.min(), C.pm25.max()))
for c in ('Denver__CO', 'Atlanta__GA'): d = C[C.city == c]; print(c, len(d), 'range %.1f-%.1f mean %.2f' % (d.pm25.min(), d.pm25.max(), d.pm25.mean()))
n = C.groupby('city').size(); print('cities >=50 cells', (n >= 50).sum(), '| cells in them', n[n >= 50].sum(), '| share %.3f' % (n[n >= 50].sum() / n.sum()))
# refit against the submitted coefficients
S = pd.read_csv(config.DATA + '/beta_PM25/betas_ALL_cities.csv'); print(S.columns.tolist())
x = Bt[(Bt.resp == 'pm25') & (Bt.model == 'C')].merge(S.rename(columns={'type': 'term'}), on=['city', 'term']); x['sub'] = x.beta_per_km2 * 0.1
print('== refit vs submitted: n coef', len(x), 'cities', x.city.nunique(), 'pearson %.4f spearman %.4f same sign %.4f median abs diff %.4f' % (np.corrcoef(x.beta, x['sub'])[0, 1], x[['beta', 'sub']].corr(method='spearman').iloc[0, 1], (np.sign(x.beta) == np.sign(x['sub'])).mean(), (x.beta - x['sub']).abs().median()))
big = x[x.city.isin(n[n >= 50].index)]; print('   cities >= 50 cells: pearson %.4f same sign %.4f' % (np.corrcoef(big.beta, big['sub'])[0, 1], (np.sign(big.beta) == np.sign(big['sub'])).mean()))
lo_c = [c for c in S.columns if 'lo' in c.lower() or 'q2' in c.lower() or 'l95' in c.lower() or 'l-95' in c.lower()]; print('   submitted interval columns:', lo_c)
# submitted coefficients by type
S['grp'] = S['type'].map({'EBF': 'tree', 'DBF': 'tree', 'ENF': 'tree', 'DNF': 'tree', 'MF': 'tree', 'ES': 'shrub', 'DS': 'shrub', 'Grass': 'grass'})
print(S.groupby('type').beta_per_km2.agg(['size', 'median', lambda s: (s < 0).mean()]).round(3))
# components
for m in ('A', 'B', 'C', 'D', 'E'):
    f = F[(F.resp == 'pm25') & (F.model == m)]; print('== model', m, 'cities', len(f), '| R2', q(f.r2), '| LOO', q(f.loo_r2), '| CV', q(f.cv_r2.dropna()), 'n_cv', f.cv_r2.notna().sum(), '| sdgp', q(f.sdgp) if f.sdgp.notna().any() else '', '| sigma', q(f.sigma), '| lscale km', q(f.lscale_cells * 1.11, 2) if f.lscale_cells.notna().any() else '',
                                                  '| shares gp/veg/cov/resid', q(f.var_gp / f.var_y, 2), q(f.var_veg / f.var_y, 2), q(f.var_cov / f.var_y, 2), q(f.var_resid / f.var_y, 2))
f = F[(F.resp == 'pm25') & (F.model == 'C')]; print('sd of PM2.5 within city (median)', q(f.y_sd), '| mean', q(f.y_mean, 2), '| sigma/sd', q(f.sigma / f.y_sd, 2), '| sdgp/sd', q(f.sdgp / f.y_sd, 2))
for c in [c for c in I if c.startswith('d_')]: s = I[c].dropna(); print('%-26s n=%d %s | >0: %.2f | >0.02: %.2f | >0.05: %.2f | >0.10: %.2f' % (c, len(s), q(s), (s > 0).mean(), (s > 0.02).mean(), (s > 0.05).mean(), (s > 0.10).mean()))
big = I[I.n >= 50]; print('cities >= 50 cells: d_r2_veg_beyond_gp', q(big.d_r2_veg_beyond_gp), '| loo', q(big.d_loo_veg_beyond_gp), '| cv', q(big.d_cv_veg_beyond_gp.dropna()), 'share>0 %.2f %.2f %.2f' % ((big.d_r2_veg_beyond_gp > 0).mean(), (big.d_loo_veg_beyond_gp > 0).mean(), (big.d_cv_veg_beyond_gp.dropna() > 0).mean()))
# coefficients
b = Bt[Bt.resp == 'pm25']
for m in ('C3', 'E3', 'B3', 'F3'):
    for t in ('tree', 'shrub', 'grass'):
        s = b[(b.model == m) & (b.term == t)]
        if len(s): print('%s %-5s cities %d median %.3f (IQR %.3f to %.3f) | neg %.3f | CrI<0 %.3f (%d) | CrI>0 %.3f (%d)' % (m, t, len(s), s.beta.median(), s.beta.quantile(.25), s.beta.quantile(.75), (s.beta < 0).mean(), (s.hi < 0).mean(), (s.hi < 0).sum(), (s.lo > 0).mean(), (s.lo > 0).sum()))
for t in ('tree', 'shrub', 'grass'):
    j = b[(b.model == 'C3') & (b.term == t)].set_index('city').join(b[(b.model == 'E3') & (b.term == t)].set_index('city'), lsuffix='_0', rsuffix='_1', how='inner')
    print('C3->E3 %-5s n=%d median %.3f -> %.3f | neg %.3f -> %.3f | CrI<0 %d -> %d (kept %d) | same sign %.3f | spearman %.3f | median ratio %.2f' % (t, len(j), j.beta_0.median(), j.beta_1.median(), (j.beta_0 < 0).mean(), (j.beta_1 < 0).mean(), (j.hi_0 < 0).sum(), (j.hi_1 < 0).sum(), ((j.hi_0 < 0) & (j.hi_1 < 0)).sum(), (np.sign(j.beta_0) == np.sign(j.beta_1)).mean(), j[['beta_0', 'beta_1']].corr(method='spearman').iloc[0, 1], (j.beta_1 / j.beta_0)[j.hi_0 < 0].median()))
    print('    tree > shrub etc: CrI width ratio %.2f' % ((j.hi_1 - j.lo_1) / (j.hi_0 - j.lo_0)).median())
j3 = b[(b.model == 'C3')].pivot(index='city', columns='term', values='beta'); print('C3: tree more negative than grass %.3f, than shrub %.3f' % ((j3.tree < j3.grass).mean(), (j3.tree < j3.shrub).mean()))
# standardized: PM difference per 10 points of cover -> coefficient per km2 x 0.1 x cell area (about 0.95 km2)
cov = pd.read_csv(B + 'out/tables/model_covariates.csv'); print(cov.sort_values('cri_pos', ascending=False).to_string())
# inventory of the covariate data
A = pd.read_parquet(B + 'out/cells_all.parquet'); ck = 'cell_km2' if 'cell_km2' in A else None; print('cells_all', len(A), A.city.nunique(), [c for c in A.columns][:80])
# ---- LaTeX rows of the per-city table
f = F[F.resp == 'pm25']; P = f.pivot(index='city', columns='model'); rows = []
t0 = b[(b.model == 'C3') & (b.term == 'tree')].set_index('city'); t1 = b[(b.model == 'E3') & (b.term == 'tree')].set_index('city')
def nm(c): a, s = c.split('__'); return a.replace('_', ' ') + ', ' + s
fm = lambda v, d=2: ('%%.%df' % d) % v if np.isfinite(v) else '--'
for c in sorted(P.index, key=nm):
    r = [nm(c), '%d' % P.loc[c, ('n', 'C')], fm(P.loc[c, ('y_mean', 'C')], 1), fm(P.loc[c, ('r2', 'A')]), fm(P.loc[c, ('r2', 'C')]), fm(P.loc[c, ('r2', 'E')]) if ('r2', 'E') in P and np.isfinite(P.loc[c, ('r2', 'E')]) else '--', fm(P.loc[c, ('sdgp', 'C')]), fm(P.loc[c, ('sigma', 'C')]), fm(P.loc[c, ('lscale_cells', 'C')] * 1.11, 1),
         '%s (%s, %s)' % (fm(t0.beta[c]), fm(t0.lo[c]), fm(t0.hi[c])), ('%s (%s, %s)' % (fm(t1.beta[c]), fm(t1.lo[c]), fm(t1.hi[c]))) if c in t1.index else '--']
    rows.append(' & '.join(r).replace('-', '$-$').replace('$-$$-$', '--') + ' \\\\')
open(B + 'out/tables/city_table_rows.tex', 'w').write('\n'.join(rows) + '\n'); print(len(rows), rows[0]); print(rows[5])
