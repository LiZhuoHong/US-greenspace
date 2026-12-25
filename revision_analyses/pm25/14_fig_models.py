"""Figure: what the spatial term, vegetation and the covariates account for, and how the vegetation coefficients change when the
covariates are added (Extended Data Fig. 4).  Run 12_collect.py, 10_pooled.py and 11_index.py first."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import sys, os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import nature_style as ns
B = config.WORK
F = pd.read_csv(B + 'out/fits_all.csv'); Bt = pd.read_csv(B + 'out/betas_all.csv'); I = pd.read_csv(B + 'out/tables/model_increment_city.csv'); P = pd.read_csv(B + 'out/tables/pooled_coefficients.csv'); G = pd.read_csv(B + 'out/tables/index_by_grade.csv')
C_GP, C_COV, C_RES = '#90C5BF', '#b07aa1', '#d9d9d9'; VC = {'tree': ns.C_TREE, 'shrub': ns.C_SHRUB, 'grass': '#d9d94a'}
fig = plt.figure(figsize=(ns.W2, 138 * ns.MM), constrained_layout=False); gs = fig.add_gridspec(2, 3, hspace=0.50, wspace=0.46, left=0.085, right=0.985, top=0.955, bottom=0.125)
# a  R2 of the three models, cities ranked
ax = fig.add_subplot(gs[0, 0]); m = F[F.resp == 'pm25'].pivot(index='city', columns='model', values='r2'); m = m.sort_values('A').reset_index(drop=True); x = np.arange(len(m))
ax.vlines(x, m.A, m.C, color=ns.C_TREE, lw=0.5, alpha=0.8, zorder=1); ax.plot(x, m.A, color=ns.INK2, lw=0.8, zorder=3, label='Spatial term only')
ax.scatter(x, m.C, s=3, color=ns.C_TREE, lw=0, zorder=2, label='Spatial term + vegetation'); ax.scatter(x[m.E.notna()], m.E.dropna(), s=3, color=C_COV, lw=0, zorder=2, alpha=0.8, label='+ covariates')
ax.set_xlabel('Cities, ranked'); ax.set_ylabel('R$^2$'); ax.set_ylim(0, 1); ax.set_xlim(-2, len(m) + 1); ax.legend(frameon=False, fontsize=5.5, loc='upper left', handletextpad=0.4, markerscale=1.8); ns.tag(ax, 'a')
# b  increment of R2 due to vegetation
ax = fig.add_subplot(gs[0, 1]); cols = [('d_r2_veg_beyond_gp', 'In sample'), ('d_loo_veg_beyond_gp', 'Leave-one-out'), ('d_cv_veg_beyond_gp', 'Spatial blocks'), ('d_r2_veg_beyond_gp_cov', 'In sample'), ('d_loo_veg_beyond_gp_cov', 'Leave-one-out'), ('d_cv_veg_beyond_gp_cov', 'Spatial blocks')]
pos = [0, 1, 2, 3.6, 4.6, 5.6]; data = [I[c].dropna() for c, _ in cols]
bp = ax.boxplot(data, positions=pos, widths=0.6, patch_artist=True, showfliers=False, whis=(10, 90), medianprops=dict(color=ns.INK, lw=0.8), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5), boxprops=dict(lw=0.5))
for b_, c in zip(bp['boxes'], [ns.C_TREE] * 3 + [C_COV] * 3): b_.set_facecolor(c); b_.set_alpha(0.75)
for p_, (c, _) in zip(pos, cols): ax.text(p_, 0.47, '%.3f' % I[c].median(), ha='center', va='top', fontsize=5.2)
ax.axhline(0, color=ns.INK2, lw=0.4, ls=':'); ax.set_xticks(pos); ax.set_xticklabels(['In\nsample', 'Leave-\none-out', 'Spatial\nblocks'] * 2, fontsize=5.0); ax.set_ylim(-0.42, 0.48); ax.set_ylabel('Change in R$^2$ when vegetation is added')
ax.text(1, -0.40, 'added to the\nspatial term', ha='center', fontsize=5.5); ax.text(4.6, -0.40, 'added to the spatial\nterm and covariates', ha='center', fontsize=5.5); ns.tag(ax, 'b')
# c  tree coefficient: submitted model against the model with covariates
ax = fig.add_subplot(gs[0, 2]); b = Bt[(Bt.resp == 'pm25') & (Bt.term == 'tree')]; x0 = b[b.model == 'C3'].set_index('city'); x1 = b[b.model == 'E3'].set_index('city'); j = x0.join(x1, lsuffix='_0', rsuffix='_1', how='inner'); lim = (-3, 1.5)
cat = np.where((j.hi_0 < 0) & (j.hi_1 < 0), 0, np.where(j.hi_0 < 0, 1, 2)); cc = [ns.C_TREE, '#b5d98a', '#bdbdbd']; lab = ['interval below zero in both', 'only without covariates', 'interval includes zero']
ax.plot(lim, lim, color=ns.INK2, lw=0.5, ls='--'); ax.axhline(0, color=ns.INK2, lw=0.4, ls=':'); ax.axvline(0, color=ns.INK2, lw=0.4, ls=':')
for k in (2, 1, 0): s = j[cat == k]; ax.scatter(s.beta_0.clip(*lim), s.beta_1.clip(*lim), s=7, color=cc[k], edgecolor=ns.INK2, lw=0.25, label='%s (%d)' % (lab[k], len(s)), zorder=3 - k)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal'); ax.set_xlabel('Tree coefficient without covariates\n(µg m$^{-3}$ per km$^2$)'); ax.set_ylabel('Tree coefficient, with covariates\n(µg m$^{-3}$ per km$^2$)'); ax.legend(frameon=False, fontsize=5.0, loc='upper left', bbox_to_anchor=(-0.02, 1.02), handletextpad=0.1, borderpad=0.1, labelspacing=0.25); ns.tag(ax, 'c')
# d  sign and credibility of the three coefficients
ax = fig.add_subplot(gs[1, 0]); k = 0; ticks = []
for t in ('tree', 'shrub', 'grass'):
    for mdl, lb in (('C3', 'without'), ('E3', 'with')):
        s = Bt[(Bt.resp == 'pm25') & (Bt.term == t) & (Bt.model == mdl)]; n = len(s); parts = [(s.hi < 0).sum(), ((s.beta < 0) & (s.hi >= 0)).sum(), ((s.beta >= 0) & (s.lo <= 0)).sum(), (s.lo > 0).sum()]; left = 0
        for v, col, al in zip(parts, [VC[t], VC[t], '#c9c9c9', '#4d4d4d'], [1.0, 0.45, 1.0, 1.0]):
            ax.barh(k, 100 * v / n, left=left, color=col, alpha=al, edgecolor='white', lw=0.4, height=0.72)
            if 100 * v / n > 7: ax.text(left + 50 * v / n, k, '%d' % round(100 * v / n), ha='center', va='center', fontsize=5.5)
            left += 100 * v / n
        ticks.append((k, t.capitalize() if lb == 'without' else '+ covariates')); k += 1
    k += 0.5
ax.set_yticks([a for a, _ in ticks]); ax.set_yticklabels([b_ for _, b_ in ticks]); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel('Cities (%)'); ns.tag(ax, 'd')
from matplotlib.patches import Patch as _P; ax.legend(handles=[_P(fc='#8c8c8c', label='negative, 95% interval below zero'), _P(fc='#8c8c8c', alpha=0.45, label='negative'), _P(fc='#c9c9c9', label='positive'), _P(fc='#4d4d4d', label='positive, interval above zero')], frameon=False, fontsize=5.2, ncol=2, loc='upper center', bbox_to_anchor=(0.42, -0.2), handlelength=1.0, columnspacing=0.8, handletextpad=0.3)
# e  pooled coefficients as groups of covariates are added
ax = fig.add_subplot(gs[1, 1]); p = P[(P.control == 'city fixed effects') & P.term.isin(['tree', 'shrub', 'grass'])]; steps = ['vegetation only', '+ traffic', '+ industry', '+ built', '+ people', '+ physical']
for i, t in enumerate(('tree', 'shrub', 'grass')):
    s = p[p.term == t].set_index('step').loc[steps]; xs = np.arange(len(steps)) + (i - 1) * 0.22; ax.errorbar(xs, s.coef_per10pt, yerr=[s.coef_per10pt - s.lo, s.hi - s.coef_per10pt], fmt='o', ms=3.2, color=VC[t], mec=ns.INK2, mew=0.4, ecolor=ns.INK2, elinewidth=0.5, label=t.capitalize())
ax.axhline(0, color=ns.INK2, lw=0.4, ls=':'); ax.set_xticks(range(len(steps))); ax.set_xticklabels(['Veg.\nonly', '+ traf-\nfic', '+ indus-\ntry', '+ built\nform', '+ peo-\nple', '+ terrain,\nweather'], fontsize=5.0); ax.set_ylim(-0.36, 0.02); ax.set_ylabel('Difference in PM$_{2.5}$ per 10 points\nof cover (µg m$^{-3}$)'); ax.legend(frameon=False, fontsize=5.5, ncol=3, loc='lower center', handletextpad=0.2, columnspacing=0.8); ns.tag(ax, 'e')
# f  index by HOLC grade
ax = fig.add_subplot(gs[1, 2]); g = G[G['sample'] == 'cities with at least 50 cells'].set_index('model'); w = 0.36
for i, (mdl, hatch) in enumerate((('submitted', None), ('E', '////'))):
    for jg, gr in enumerate('ABCD'): ax.bar(jg + (i - 0.5) * w, -g.loc[mdl, gr], width=w, color=ns.GRADE[gr], edgecolor=ns.INK2, lw=0.4, hatch=hatch)
ax.set_xticks(range(4)); ax.set_xticklabels(list('ABCD')); ax.set_xlabel('HOLC grade'); ax.set_ylabel('Greenspace-associated PM$_{2.5}$\ndifference (µg m$^{-3}$ lower)'); ax.set_ylim(0, 1.3)
from matplotlib.patches import Patch; ax.legend(handles=[Patch(fc='white', ec=ns.INK2, lw=0.4, label='Coefficients of Eq. 10'), Patch(fc='white', ec=ns.INK2, lw=0.4, hatch='////', label='Coefficients estimated with covariates')], frameon=False, fontsize=5.5, loc='upper right'); ns.tag(ax, 'f')
fig.set_layout_engine('none')
for e in ('pdf', 'png'): fig.savefig(B + f'fig/PM_models.{e}', dpi=400)
print('saved')
