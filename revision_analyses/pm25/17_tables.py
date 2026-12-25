"""LaTeX rows of the supplementary tables on the PM2.5 analysis (written to out/tables/tex/)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import numpy as np, pandas as pd, os
B = config.WORK; O = B + 'out/tables/tex/'; os.makedirs(O, exist_ok=True)
F = pd.read_csv(B + 'out/fits_all.csv'); Bt = pd.read_csv(B + 'out/betas_all.csv'); I = pd.read_csv(B + 'out/tables/model_increment_city.csv')
def f(v, d=2):
    if v is None or not np.isfinite(v): return '--'
    s = ('%%.%df' % d) % v
    if float(s) == 0: s = s.replace('-', '')
    return s.replace('-', '$-$')
q = lambda s, d=2: '%s (%s to %s)' % (f(s.median(), d), f(s.quantile(.25), d), f(s.quantile(.75), d)) if len(s.dropna()) else '--'
pc = lambda v: '%d' % round(100 * v)
big = set(I[I.n >= 50].city); f0 = F[F.resp == 'pm25']
NM = {'A': 'Spatial term', 'B': 'Vegetation', 'C': 'Spatial term + vegetation (Eq.~10)', 'D': 'Spatial term + covariates', 'E': 'Spatial term + vegetation + covariates', 'F': 'Vegetation + covariates'}
# ---- table: explained variance and variance components
r1, r2 = [], []
for sample, sel in (('212', None), ('181', big)):
    for m in (['A', 'B', 'C'] if sel is None else ['A', 'B', 'C', 'D', 'E', 'F']):
        x = f0[f0.model == m]; x = x if sel is None else x[x.city.isin(sel)]; vy = x.var_y
        r1.append(' & '.join([NM[m], '%d' % len(x), q(x.r2), q(x.loo_r2), q(x.cv_r2) if sel is not None else '--']) + ' \\\\')
        r2.append(' & '.join([NM[m], '%d' % len(x), q(x.var_gp / vy) if m in 'ACDE' else '--', q(x.var_veg / vy) if m in 'BCEF' else '--', q(x.var_cov / vy) if m in 'DEF' else '--', q(x.var_resid / vy), q(x.sdgp) if m in 'ACDE' else '--', q(x.sigma), q(x.lscale_cells * 1.11, 1) if m in 'ACDE' else '--']) + ' \\\\')
    if sel is None: r1.append('\\midrule'); r2.append('\\midrule')
open(O + 'fit.tex', 'w').write('\n'.join(r1) + '\n'); open(O + 'components.tex', 'w').write('\n'.join(r2) + '\n')
# ---- table: increments
r = []
for lab, cols, sel in (('Vegetation added to the spatial term', ('d_r2_veg_beyond_gp', 'd_loo_veg_beyond_gp', None), None), ('Vegetation added to the spatial term', ('d_r2_veg_beyond_gp', 'd_loo_veg_beyond_gp', 'd_cv_veg_beyond_gp'), big),
                       ('Vegetation added to the spatial term and covariates', ('d_r2_veg_beyond_gp_cov', 'd_loo_veg_beyond_gp_cov', 'd_cv_veg_beyond_gp_cov'), big), ('Covariates added to the spatial term and vegetation', ('d_r2_cov_beyond_gp_veg', 'd_loo_cov_beyond_gp_veg', 'd_cv_cov_beyond_gp_veg'), big)):
    x = I if sel is None else I[I.city.isin(sel)]; cells = [lab, '%d' % len(x)]
    for c in cols: cells += ['--', '--'] if c is None else [q(x[c].dropna(), 3), pc((x[c].dropna() > 0).mean())]
    r.append(' & '.join(cells) + ' \\\\')
open(O + 'increment.tex', 'w').write('\n'.join(r) + '\n')
# ---- table: coefficients of the three growth forms
b = Bt; r = []
def row(lab, resp, m, sel=None):
    out = []
    for t in ('tree', 'shrub', 'grass'):
        s = b[(b.resp == resp) & (b.model == m) & (b.term == t)]; s = s if sel is None else s[s.city.isin(sel)]
        out.append(' & '.join([lab if t == 'tree' else '', t.capitalize(), '%d' % len(s), q(s.beta), pc((s.beta < 0).mean()), pc((s.hi < 0).mean()), pc((s.lo > 0).mean())]) + ' \\\\')
    return out
r += row('Spatial term + vegetation, all cities', 'pm25', 'C3'); r += row('Spatial term + vegetation', 'pm25', 'C3', big); r += row('Spatial term + vegetation + covariates', 'pm25', 'E3', big); r += row('Vegetation only', 'pm25', 'B3', big); r += row('Vegetation + covariates, no spatial term', 'pm25', 'F3', big)
open(O + 'coef3.tex', 'w').write('\n'.join(r) + '\n'); r = []
for resp, lab in (('pm25', 'Version 1, August 2022 (as analysed)'), ('ghap_v2_202208', 'Version 2, August 2022'), ('ghap_v2_2022jja', 'Version 2, June--August 2022'), ('ghap_v2_2022', 'Version 2, annual mean 2022'), ('ghap_v2_202108', 'Version 2, August 2021')):
    for m, ml in (('C3', 'no'), ('E3', 'yes')):
        for t in ('tree', 'shrub', 'grass'):
            s = b[(b.resp == resp) & (b.model == m) & (b.term == t)].set_index('city'); s0 = b[(b.resp == 'pm25') & (b.model == m) & (b.term == t)].set_index('city'); j = s.join(s0, rsuffix='_0', how='inner')
            r.append(' & '.join([lab if (t == 'tree' and m == 'C3') else '', ml if t == 'tree' else '', t.capitalize(), '%d' % len(s), q(s.beta), pc((s.beta < 0).mean()), pc((s.hi < 0).mean()), '--' if resp == 'pm25' else pc((np.sign(j.beta) == np.sign(j.beta_0)).mean()), '--' if resp == 'pm25' else f(j[['beta', 'beta_0']].corr(method='spearman').iloc[0, 1])]) + ' \\\\')
    r.append('\\addlinespace')
open(O + 'periods.tex', 'w').write('\n'.join(r[:-1]) + '\n')
# ---- table: eight types, robustness to each group of covariates
T8 = ['EBF', 'DBF', 'ENF', 'DNF', 'MF', 'ES', 'DS', 'Grass']; LN = {'EBF': 'Evergreen broadleaf tree', 'DBF': 'Deciduous broadleaf tree', 'ENF': 'Evergreen needleleaf tree', 'DNF': 'Deciduous needleleaf tree', 'MF': 'Mixed tree', 'ES': 'Evergreen shrub', 'DS': 'Deciduous shrub', 'Grass': 'Grass'}; r = []
bb = b[(b.resp == 'pm25') & b.city.isin(big)]
for t in T8:
    x0 = bb[(bb.model == 'C') & (bb.term == t)].set_index('city'); cells = [LN[t], '%d' % len(x0), f(x0.beta.median()), pc((x0.beta < 0).mean()), pc((x0.hi < 0).mean())]
    for m in ('G_traffic', 'G_industry', 'G_built', 'G_people', 'G_physical', 'E', 'S'):
        x1 = bb[(bb.model == m) & (bb.term == t)].set_index('city'); j = x0.join(x1, rsuffix='_1', how='inner'); cells.append(pc((np.sign(j.beta) == np.sign(j.beta_1)).mean()))
    x1 = bb[(bb.model == 'E') & (bb.term == t)]; cells += [f(x1.beta.median()), pc((x1.beta < 0).mean()), pc((x1.hi < 0).mean())]; r.append(' & '.join(cells) + ' \\\\')
open(O + 'coef8.tex', 'w').write('\n'.join(r) + '\n')
# ---- table: pooled model
P = pd.read_csv(B + 'out/tables/pooled_coefficients.csv'); r = []; SL = {'vegetation only': 'Vegetation only', '+ traffic': '+ traffic', '+ industry': '+ industrial sources', '+ built': '+ built form', '+ people': '+ population, income, education', '+ physical': '+ terrain, weather, upwind sources'}
for ctl, cl in (('city fixed effects', 'City fixed effects'), ('city fixed effects and city-specific trend surface', 'City fixed effects and a quadratic trend surface in each city')):
    r.append('\\multicolumn{6}{l}{\\textit{%s}} \\\\' % cl)
    for st, sl in SL.items():
        x = P[(P.control == ctl) & (P.step == st)].set_index('term'); r.append(' & '.join([sl, '%d' % x.n_cov.iloc[0]] + ['%s (%s to %s)' % (f(x.coef_per10pt[t], 3), f(x.lo[t], 3), f(x.hi[t], 3)) for t in ('tree', 'shrub', 'grass')] + [f(x.r2_within.iloc[0], 3)]) + ' \\\\')
    r.append('\\addlinespace')
open(O + 'pooled.tex', 'w').write('\n'.join(r[:-1]) + '\n'); print(P.control.unique(), P.step.unique())
# ---- table: ground
A = pd.read_csv(B + 'out/tables/ground_accuracy.csv'); r = []
for _, x in A.iterrows():
    if x.src == 'pa' and 'without' in x['product']: continue
    r.append(' & '.join([{'aqs': 'EPA monitors', 'pa': 'PurpleAir sensors'}[x.src], {'V1 August 2022 x 0.1 (as analysed, rescaled)': 'Version 1, with the scale factor', 'V1 stored values without the scale factor': 'Version 1, stored values', 'V2 August 2022': 'Version 2'}[x['product']], {'monitors inside the 1-km cells of the 212 cities': 'In the grid cells of the study', 'all AQS sites of the conterminous US with at least 8 days': 'All sites, conterminous United States'}[x['sample']], format(int(x.n), ','), f(x.obs_mean), f(x.prod_mean), f(x.r), f(x.bias), f(x.rmse), f(x.between_r), f(x.within_r)]) + ' \\\\')
open(O + 'ground_acc.tex', 'w').write('\n'.join(r) + '\n'); r = []
S = pd.read_csv(B + 'out/tables/ground_specs.csv'); S = S[(S.term == 'tree') & (S.outcome == 'measured')]
SPL = {'monitors and sensors weighted equally': 'Monitors and sensors weighted equally', 'monitors and sensors weighted equally, with covariates': '\\quad with covariates', 'cities weighted equally': 'Cities weighted equally', 'cities weighted equally, with covariates': '\\quad with covariates', 'city-by-city slopes, random-effects mean': 'Slopes estimated city by city, random-effects mean'}
for src, sl in (('both', 'EPA monitors and PurpleAir sensors'), ('pa', 'PurpleAir sensors only')):
    r.append('\\multicolumn{7}{l}{\\textit{%s}} \\\\' % sl)
    for sp, lab in SPL.items():
        x = S[(S.src == src) & (S.spec == sp)].set_index('radius'); r.append(' & '.join([lab, format(int(x.n[1000]), ','), '%d' % x.cities[1000]] + ['%s (%s to %s)' % (f(x.coef_per10pt[k], 2), f(x.lo[k], 2), f(x.hi[k], 2)) for k in (100, 250, 500, 1000)]) + ' \\\\')
    r.append('\\addlinespace')
open(O + 'ground_reg.tex', 'w').write('\n'.join(r[:-1]) + '\n')
T2 = pd.read_csv(B + 'out/tables/ground_two_cities.csv'); r = []
for _, x in T2[T2.radius.isin([100, 1000])].iterrows(): r.append(' & '.join([x.city.split('__')[0].replace('_', ' ') + ', CA', {100: '100~m', 1000: '1~km'}[x.radius], format(int(x.n), ','), f(x.r_tree_elev, 2), '%s (%s)' % (f(x.slope, 2), f(x.se, 2)), '%s (%s)' % (f(x.slope_elev, 2), f(x.se_elev, 2)), '%s (%s)' % (f(x.slope_product, 2), f(x.se_product, 2))]) + ' \\\\')
open(O + 'ground_two.tex', 'w').write('\n'.join(r) + '\n')
for fn in sorted(os.listdir(O)): print('=====', fn); print(open(O + fn).read()[:1800])
