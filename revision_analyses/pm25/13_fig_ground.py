"""Figure: the PM2.5 product and the vegetation association against independent ground measurements (Extended Data Fig. 4).
a product against EPA AQS monitors; b product against PurpleAir sensors (city medians); c Denver; d measured PM2.5 against tree cover
within cities; e coefficient of tree cover from measurements and from the product, by buffer radius, without and with covariates.
Los Angeles and Oakland are analysed separately (09b_ground_specs.py) and are drawn as open symbols in d."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import sys, os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import nature_style as ns
B = config.WORK; os.makedirs(B + 'fig', exist_ok=True)
Q = pd.read_parquet(B + 'out/ground_points.parquet'); C = pd.read_parquet(B + 'out/cells.parquet'); C = C[(C.pm25_raw >= 1) & (C.pm25_raw <= 1000)]
C_AQS, C_PA, C_PROD = '#343434', '#4f9a92', '#b07aa1'
fig = plt.figure(figsize=(ns.W2, 132 * ns.MM), constrained_layout=False); gs = fig.add_gridspec(2, 6, hspace=0.42, wspace=1.6, left=0.07, right=0.985, top=0.95, bottom=0.085)
# a
ax = fig.add_subplot(gs[0, 0:2]); q = Q[(Q.src == 'aqs') & Q.cellcity.notna() & Q.pm25.notna()]; lim = (0, 16)
ax.plot(lim, lim, color=ns.INK2, lw=0.5, ls='--', zorder=1); ax.scatter(q.obs, q.pm25, s=7, color=C_AQS, alpha=0.55, lw=0, zorder=2); ax.set_xlim(lim); ax.set_ylim(lim)
r = np.corrcoef(q.obs, q.pm25)[0, 1]; ax.text(0.04, 0.96, 'n = %d monitors, %d cities\nr = %.2f\nmean difference = %+.1f µg m$^{-3}$\nRMSE = %.1f µg m$^{-3}$' % (len(q), q.city.nunique(), r, (q.pm25 - q.obs).mean(), np.sqrt(((q.pm25 - q.obs) ** 2).mean())), transform=ax.transAxes, va='top', fontsize=5.5)
ax.set_xlabel('EPA monitor, August 2022 mean (µg m$^{-3}$)'); ax.set_ylabel('PM$_{2.5}$ product, cell of the\nmonitor (µg m$^{-3}$)'); ns.tag(ax, 'a')
# b
ax = fig.add_subplot(gs[0, 2:4]); p = Q[(Q.src == 'pa') & Q.cellcity.notna() & Q.pm25.notna()]; g = p.groupby('city').agg(obs=('obs', 'median'), prod=('pm25', 'median'), n=('obs', 'size')); g = g[g.n >= 5]; lim = (0, 20)
ax.plot(lim, lim, color=ns.INK2, lw=0.5, ls='--', zorder=1); ax.scatter(g.obs, g['prod'], s=4 + 2.2 * np.sqrt(g.n), color=C_PA, alpha=0.7, lw=0.3, edgecolor='white', zorder=2); ax.set_xlim(lim); ax.set_ylim(lim)
for c in g.index[(g['prod'] - g.obs).abs() > 5.5]: lowx = g.obs[c] < 3; ax.annotate(c.split('__')[0].replace('_', ' '), (g.obs[c], g['prod'][c]), xytext=(-3, 5) if lowx else (5, 0), textcoords='offset points', fontsize=5, va='bottom' if lowx else 'center', ha='left')
ax.set_xticks([0, 5, 10, 15, 20]); ax.set_yticks([0, 5, 10, 15, 20])
ax.text(0.97, 0.04, '%d cities with at least 5 sensors\n(%s sensors)\nr = %.2f' % (len(g), format(int(g.n.sum()), ','), np.corrcoef(g.obs, g['prod'])[0, 1]), transform=ax.transAxes, va='bottom', ha='right', fontsize=5.5)
ax.set_xlabel('PurpleAir sensors, city median (µg m$^{-3}$)'); ax.set_ylabel('PM$_{2.5}$ product, city median (µg m$^{-3}$)'); ns.tag(ax, 'b')
# c Denver
ax = fig.add_subplot(gs[0, 4:6]); d = C[C.city == 'Denver__CO']; qa = Q[(Q.cellcity == 'Denver__CO')]; rng = np.random.default_rng(1)
parts = [('Product\n(cells)', d.pm25.values, C_PROD), ('EPA\nmonitors', qa[qa.src == 'aqs'].obs.values, C_AQS), ('PurpleAir\nsensors', qa[qa.src == 'pa'].obs.values, C_PA)]
for i, (lab, v, col) in enumerate(parts):
    ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=5, color=col, alpha=0.55, lw=0); ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color=ns.INK, lw=1.0); ax.text(i, 15.3, 'n = %d\n%.1f–%.1f' % (len(v), v.min(), v.max()), ha='center', va='top', fontsize=5.5)
ax.set_xticks(range(3)); ax.set_xticklabels([p_[0] for p_ in parts]); ax.set_ylim(0, 15.5); ax.set_xlim(-0.6, 2.6); ax.set_ylabel('PM$_{2.5}$, August 2022 (µg m$^{-3}$)'); ax.set_title('Denver, CO', fontsize=7, pad=3); ns.tag(ax, 'c')
# d slope of measured PM2.5 on tree cover within 1 km, city by city (cities with at least 10 monitors or sensors)
S = pd.read_csv(B + 'out/tables/ground_specs.csv'); CS = pd.read_csv(B + 'out/tables/ground_city_slopes.csv'); cs = CS[(CS.src == 'both') & (CS.radius == 1000) & (CS.outcome == 'measured')].sort_values('n')
ax = fig.add_subplot(gs[1, 0:3]); ax.axhline(0, color=ns.INK2, lw=0.4, ls=':'); YL = (-1.3, 1.3); cl = cs.assign(lo=(cs.slope - 1.96 * cs.se).clip(lower=YL[0]), hi=(cs.slope + 1.96 * cs.se).clip(upper=YL[1])); inr = cl.slope.between(*YL)
ax.vlines(cl.n[inr], cl.lo[inr], cl.hi[inr], color='#9a9a9a', lw=0.5, zorder=1); ax.scatter(cl.n[inr], cl.slope[inr], s=4 + 1.6 * np.sqrt(cl.n[inr]), color=['white' if sp_ else (ns.C_TREE if v < 0 else '#c9a15a') for v, sp_ in zip(cl.slope[inr], cl.separate[inr])], edgecolor=ns.INK2, lw=[0.7 if sp_ else 0.35 for sp_ in cl.separate[inr]], zorder=3)
for _, r_ in cl[~inr].iterrows(): ax.annotate('', (r_.n, YL[0] + 0.02 if r_.slope < 0 else YL[1] - 0.02), xytext=(r_.n, YL[0] + 0.22 if r_.slope < 0 else YL[1] - 0.22), arrowprops=dict(arrowstyle='-|>', color='#9a9a9a', lw=0.5))
OFF = {'Oakland': (-4, 7, 'right', 'bottom'), 'Los Angeles': (3, -7, 'center', 'top')}
for _, r_ in cl[cl.n >= 100].iterrows(): nm = r_.city.split('__')[0].replace('_', ' '); o = OFF.get(nm, (0, 7, 'center', 'bottom') if r_.slope > 0 else (0, -7, 'center', 'top')); ax.annotate(nm, (r_.n, r_.slope), xytext=o[:2], textcoords='offset points', fontsize=5, ha=o[2], va=o[3])
m = S[(S.src == 'both') & (S.radius == 1000) & (S.outcome == 'measured') & (S.spec == 'city-by-city slopes, random-effects mean')].iloc[0]; ax.axhspan(m.lo, m.hi, color='#bdbdbd', alpha=0.35, lw=0, zorder=0); ax.axhline(m.coef_per10pt, color=ns.INK2, lw=0.7, zorder=0)
ax.set_xscale('log'); ax.set_xlim(8.5, 800); ax.set_ylim(*YL); ax.set_xticks([10, 30, 100, 300]); ax.set_xticklabels(['10', '30', '100', '300']); ax.set_xlabel('Monitors and sensors in the city'); ax.set_ylabel('Slope of measured PM$_{2.5}$ on tree cover\nwithin 1 km (µg m$^{-3}$ per 10 points)')
ax.text(0.985, 0.04, ('%d cities (filled); slope negative in %d\nrandom-effects mean %.2f (%.2f to %.2f)' % (m.cities, m.n_negative, m.coef_per10pt, m.lo, m.hi)).replace('-0.00', '0.00').replace('-', '\u2212').replace('random\u2212effects', 'random-effects'), transform=ax.transAxes, ha='right', va='bottom', fontsize=5.5); ns.tag(ax, 'd')
# e coefficient of tree cover by radius under three specifications; band = the product in all cells (pooled model)
ax = fig.add_subplot(gs[1, 3:6]); t = S[(S.src == 'both') & (S.term == 'tree') & (S.outcome == 'measured')]
try:
    P = pd.read_csv(B + 'out/tables/pooled_coefficients.csv'); pp = P[(P.control == 'city fixed effects') & (P.term == 'tree') & (P.step == 'vegetation only')].iloc[0]
    ax.axhspan(pp.lo, pp.hi, color=ns.C_TREE, alpha=0.25, lw=0, zorder=0); ax.axhline(pp.coef_per10pt, color=ns.C_TREE, lw=0.8, zorder=1); ax.text(3.45, -0.345, 'Green band: PM$_{2.5}$ product, all grid cells', ha='right', va='bottom', fontsize=5.5)
except Exception as ex: print('no pooled table', ex)
SP = (('monitors and sensors weighted equally', 'o', C_AQS, C_AQS, 'Monitors and sensors weighted equally'), ('monitors and sensors weighted equally, with covariates', 's', C_AQS, 'white', 'With covariates for roads, industry, and elevation'), ('cities weighted equally', 'D', '#9a9a9a', '#9a9a9a', 'Cities weighted equally'))
for j, (m_, mk, col, mfc, lab) in enumerate(SP):
    s = t[t.spec == m_].sort_values('radius'); xs = np.arange(len(s)) + (j - 1) * 0.2
    ax.errorbar(xs, s.coef_per10pt, yerr=[s.coef_per10pt - s.lo, s.hi - s.coef_per10pt], fmt=mk, ms=3.4, color=col, mfc=mfc, mec=col, mew=0.7, ecolor=col, elinewidth=0.6, label=lab, zorder=3)
ax.axhline(0, color=ns.INK2, lw=0.4, ls=':'); ax.set_xticks(range(4)); ax.set_xticklabels(['100 m', '250 m', '500 m', '1 km']); ax.set_xlim(-0.5, 3.5); ax.set_ylim(-0.36, 0.36); ax.set_xlabel('Radius around the monitor or sensor in which tree cover is measured'); ax.set_ylabel('Difference in measured PM$_{2.5}$ per\n10 points of tree cover (µg m$^{-3}$)')
ax.legend(loc='upper left', fontsize=5.3, frameon=False, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.25); ns.tag(ax, 'e')
fig.set_layout_engine('none')
for e in ('pdf', 'png'): fig.savefig(B + f'fig/PM_ground.{e}', dpi=400)
print('saved')
