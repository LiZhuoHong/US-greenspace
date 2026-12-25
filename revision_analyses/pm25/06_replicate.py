"""Check of the re-implemented model against the submitted coefficients (beta_PM25/betas_ALL_cities.csv), on the stored PM2.5 values
(without the scale factor of 0.1), as in the submitted run. Output: out/replicate_betas.csv"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from pm_model import Model
B = config.WORK; T = ['EBF', 'DBF', 'ENF', 'DNF', 'MF', 'ES', 'DS', 'Grass']
C = pd.read_parquet(B + 'out/cells.parquet'); S = pd.read_csv(config.DATA + '/beta_PM25/betas_ALL_cities.csv')
cities = sys.argv[1:] or sorted(S.city.unique()); R = []
for c in cities:
    d = C[(C.city == c) & (C.pm25_raw >= 1) & (C.pm25_raw <= 1000)]; t0 = time.time()
    if len(d) < 50: continue
    X = d[['km2_' + t for t in T]].values; sd = X.std(0, ddof=1); keep = sd > 0; m = Model(d.pm25_raw.values, X[:, keep], d[['row', 'col']].values).sample().coef_draws()
    b = m.coef[:, 1:1 + m.p] / sd[keep][None]
    for j, t in enumerate(np.array(T)[keep]): R.append(dict(city=c, type=t, beta_new=np.median(b[:, j]), lo_new=np.quantile(b[:, j], .025), hi_new=np.quantile(b[:, j], .975), pneg_new=(b[:, j] < 0).mean(), rhat_new=m.rhat.max(), n=len(d), k=m.k))
    print(c, len(d), 'k', m.k, 'rhat %.3f' % m.rhat.max(), '%.1fs' % (time.time() - t0), flush=True)
R = pd.DataFrame(R).merge(S, on=['city', 'type'], how='left'); R.to_csv(B + 'out/replicate_betas.csv', index=False); q = R.dropna(subset=['beta_per_km2'])
print('pairs', len(q), 'cities', q.city.nunique(), '| pearson r %.4f' % np.corrcoef(q.beta_new, q.beta_per_km2)[0, 1], '| spearman %.4f' % q[['beta_new', 'beta_per_km2']].corr(method='spearman').iloc[0, 1], '| sign agreement %.3f' % (np.sign(q.beta_new) == np.sign(q.beta_per_km2)).mean())
w = (q.hi_new - q.lo_new) / (q.CrI_high - q.CrI_low); print('ratio of interval widths: median %.3f (IQR %.3f-%.3f)' % (w.median(), w.quantile(.25), w.quantile(.75)), '| median |diff| / interval width %.3f' % ((q.beta_new - q.beta_per_km2).abs() / (q.CrI_high - q.CrI_low)).median())
print(q[['city', 'type', 'beta_new', 'beta_per_km2', 'lo_new', 'CrI_low', 'hi_new', 'CrI_high', 'pneg_new', 'prob_negative']].round(2).head(24).to_string(index=False))
