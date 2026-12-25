"""Collects the per-city model results and writes the summary tables (Supplementary Note 8; Supplementary Tables 17-22).
Outputs: out/fits_all.csv, out/betas_all.csv, out/covs_all.csv, out/tables/model_*.csv"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import glob, os, numpy as np, pandas as pd
B = config.WORK
rd = lambda pat: pd.concat([pd.read_csv(f) for f in glob.glob(B + 'out/models/' + pat) if os.path.getsize(f) > 5], ignore_index=True)
# main response from the main runs; the other periods and the newer version of the product from the PM_ALT runs
F = pd.concat([rd('*_fits.csv').query("resp == 'pm25'"), rd('*_fits_alt.csv')], ignore_index=True); Bt = pd.concat([rd('*_betas.csv').query("resp == 'pm25'"), rd('*_betas_alt.csv')], ignore_index=True)
Cv = pd.concat([rd('*_cov.csv').query("resp == 'pm25'"), rd('*_cov_alt.csv')], ignore_index=True)
F.to_csv(B + 'out/fits_all.csv', index=False); Bt.to_csv(B + 'out/betas_all.csv', index=False); Cv.to_csv(B + 'out/covs_all.csv', index=False)
print('cities', F.city.nunique(), '| max rhat', F.rhat.max().round(3), '| fits with rhat > 1.05:', int((F.rhat > 1.05).sum()), 'of', len(F))
q = lambda s: '%.3f (%.3f to %.3f)' % (s.median(), s.quantile(.25), s.quantile(.75))
M = F[F.resp == 'pm25'].pivot(index='city', columns='model'); R = []
# ---- variance components and R2 of every model
for m in ['A', 'B', 'C', 'D', 'E', 'F', 'S', 'G_traffic', 'G_industry', 'G_built', 'G_people', 'G_physical', 'C3', 'E3']:
    x = F[(F.resp == 'pm25') & (F.model == m)]; vy = x.var_y
    R.append(dict(model=m, cities=len(x), r2=q(x.r2), loo_r2=q(x.loo_r2) if x.loo_r2.notna().any() else '', cv_r2=q(x.cv_r2) if x.cv_r2.notna().any() else '', share_gp=q(x.var_gp / vy), share_veg=q(x.var_veg / vy), share_cov=q(x.var_cov / vy), share_resid=q(x.var_resid / vy),
                  sigma=q(x.sigma), sdgp=q(x.sdgp) if x.sdgp.notna().any() else '', lscale_km=q(x.lscale_cells * 1.11) if 'lscale_cells' in x and x.lscale_cells.notna().any() else ''))
T = pd.DataFrame(R); T.to_csv(B + 'out/tables/model_components.csv', index=False); print(T.to_string())
# ---- incremental contribution of vegetation
inc = pd.DataFrame({'city': M.index, 'n': M[('n', 'C')].values, 'y_sd': M[('y_sd', 'C')].values, 'y_mean': M[('y_mean', 'C')].values, 'r2_A': M[('r2', 'A')].values, 'r2_B': M[('r2', 'B')].values, 'r2_C': M[('r2', 'C')].values, 'r2_D': M[('r2', 'D')].values, 'r2_E': M[('r2', 'E')].values,
                    'd_r2_veg_beyond_gp': (M[('r2', 'C')] - M[('r2', 'A')]).values, 'd_loo_veg_beyond_gp': (M[('loo_r2', 'C')] - M[('loo_r2', 'A')]).values, 'd_cv_veg_beyond_gp': (M[('cv_r2', 'C')] - M[('cv_r2', 'A')]).values,
                    'd_r2_veg_beyond_gp_cov': (M[('r2', 'E')] - M[('r2', 'D')]).values, 'd_loo_veg_beyond_gp_cov': (M[('loo_r2', 'E')] - M[('loo_r2', 'D')]).values, 'd_cv_veg_beyond_gp_cov': (M[('cv_r2', 'E')] - M[('cv_r2', 'D')]).values,
                    'd_r2_cov_beyond_gp_veg': (M[('r2', 'E')] - M[('r2', 'C')]).values, 'd_loo_cov_beyond_gp_veg': (M[('loo_r2', 'E')] - M[('loo_r2', 'C')]).values, 'd_cv_cov_beyond_gp_veg': (M[('cv_r2', 'E')] - M[('cv_r2', 'C')]).values,
                    'share_gp_C': (M[('var_gp', 'C')] / M[('var_y', 'C')]).values, 'share_veg_C': (M[('var_veg', 'C')] / M[('var_y', 'C')]).values, 'share_resid_C': (M[('var_resid', 'C')] / M[('var_y', 'C')]).values,
                    'share_gp_E': (M[('var_gp', 'E')] / M[('var_y', 'E')]).values, 'share_veg_E': (M[('var_veg', 'E')] / M[('var_y', 'E')]).values, 'share_cov_E': (M[('var_cov', 'E')] / M[('var_y', 'E')]).values, 'share_resid_E': (M[('var_resid', 'E')] / M[('var_y', 'E')]).values,
                    'sigma_C': M[('sigma', 'C')].values, 'sdgp_C': M[('sdgp', 'C')].values, 'lscale_C': M[('lscale_cells', 'C')].values, 'cv_r2_A': M[('cv_r2', 'A')].values, 'cv_r2_C': M[('cv_r2', 'C')].values, 'cv_r2_E': M[('cv_r2', 'E')].values, 'loo_A': M[('loo_r2', 'A')].values, 'loo_C': M[('loo_r2', 'C')].values, 'loo_E': M[('loo_r2', 'E')].values})
inc.to_csv(B + 'out/tables/model_increment_city.csv', index=False)
for c in [c for c in inc if c.startswith('d_')]: print('%-28s %s | share of cities > 0: %.2f | > 0.02: %.2f' % (c, q(inc[c]), (inc[c] > 0).mean(), (inc[c] > 0.02).mean()))
# ---- coefficients: submitted model against the models with covariates
b = Bt[Bt.resp == 'pm25']; R = []
def comp(m0, m1, terms, label):
    for t in terms:
        x = b[(b.model == m0) & (b.term == t)].set_index('city'); y = b[(b.model == m1) & (b.term == t)].set_index('city'); j = x.join(y, lsuffix='_0', rsuffix='_1', how='inner')
        if len(j) < 5: continue
        s0 = (j.hi_0 < 0); s1 = (j.hi_1 < 0); p0 = (j.lo_0 > 0); p1 = (j.lo_1 > 0)
        R.append(dict(comparison=label, term=t, cities=len(j), median_0=j.beta_0.median(), median_1=j.beta_1.median(), neg_0=(j.beta_0 < 0).mean(), neg_1=(j.beta_1 < 0).mean(), cri_neg_0=s0.mean(), cri_neg_1=s1.mean(), cri_pos_0=p0.mean(), cri_pos_1=p1.mean(),
                      same_sign=(np.sign(j.beta_0) == np.sign(j.beta_1)).mean(), r_spearman=j[['beta_0', 'beta_1']].corr(method='spearman').iloc[0, 1], cri_neg_kept=(s0 & s1).sum() / max(s0.sum(), 1), ratio_std=(j.beta_std_1.abs().median() / j.beta_std_0.abs().median()),
                      median_ratio_among_cri_neg=(j.beta_1[s0] / j.beta_0[s0]).median()))
T8 = ['EBF', 'DBF', 'ENF', 'DNF', 'MF', 'ES', 'DS', 'Grass']; G3 = ['tree', 'shrub', 'grass']
comp('C3', 'E3', G3, 'all covariates'); comp('C', 'E', T8, 'all covariates'); comp('C', 'S', T8, 'Spatial+')
for g in ('traffic', 'industry', 'built', 'people', 'physical'): comp('C', 'G_' + g, T8, g)
T = pd.DataFrame(R); T.to_csv(B + 'out/tables/model_coefficients.csv', index=False); print(T.round(3).to_string())
# ---- other periods and the newer version of the product
R = []
for resp in ('ghap_v2_202208', 'ghap_v2_2022jja', 'ghap_v2_2022', 'ghap_v2_202108'):
    for m in ('C3', 'E3'):
        for t in G3:
            x = Bt[(Bt.resp == 'pm25') & (Bt.model == m) & (Bt.term == t)].set_index('city'); y = Bt[(Bt.resp == resp) & (Bt.model == m) & (Bt.term == t)].set_index('city'); j = x.join(y, lsuffix='_0', rsuffix='_1', how='inner')
            R.append(dict(resp=resp, model=m, term=t, cities=len(j), median_main=j.beta_0.median(), median_other=j.beta_1.median(), neg_main=(j.beta_0 < 0).mean(), neg_other=(j.beta_1 < 0).mean(), cri_neg_main=(j.hi_0 < 0).mean(), cri_neg_other=(j.hi_1 < 0).mean(), cri_pos_other=(j.lo_1 > 0).mean(), same_sign=(np.sign(j.beta_0) == np.sign(j.beta_1)).mean(), r_spearman=j[['beta_0', 'beta_1']].corr(method='spearman').iloc[0, 1]))
    fa = F[(F.resp == resp)].pivot(index='city', columns='model', values='r2'); fy = F[(F.resp == resp) & (F.model == 'A')].set_index('city')
    R.append(dict(resp=resp, model='A,C', term='R2', cities=len(fa), median_main=fa['A'].median(), median_other=fa['C'].median(), neg_main=(fa['C'] - fa['A']).median(), neg_other=fy.y_sd.median()))
T = pd.DataFrame(R); T.to_csv(B + 'out/tables/model_periods.csv', index=False); print(T.round(3).to_string())
# ---- covariates in the full model: how often each one has a credible association with PM2.5
c = Cv[(Cv.resp == 'pm25') & (Cv.model == 'E')]; T = c.groupby('term').agg(cities=('city', 'size'), median_std=('beta_std', 'median'), share_pos=('beta_std', lambda s: (s > 0).mean()), cri_pos=('lo', lambda s: (s > 0).mean()), cri_neg=('hi', lambda s: (s < 0).mean())).round(3); T.to_csv(B + 'out/tables/model_covariates.csv'); print(T.to_string())
