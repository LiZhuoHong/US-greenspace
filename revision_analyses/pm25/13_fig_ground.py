"""Extended Data Fig. 4: the PM2.5 product against the EPA AQS monitors, August 2022."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import nature_style as ns
B = config.WORK; os.makedirs(B + 'fig', exist_ok=True); U = 'µg m$^{-3}$'; lim = (0, 16)
Q = pd.read_parquet(B + 'out/ground_points.parquet'); q = Q[(Q.src == 'aqs') & Q.cellcity.notna() & Q.pm25.notna()]
fig, ax = plt.subplots(figsize=(68 * ns.MM, 64 * ns.MM), constrained_layout=False); fig.set_layout_engine('none'); fig.subplots_adjust(left=0.18, right=0.97, top=0.96, bottom=0.17)
ax.plot(lim, lim, color=ns.INK2, lw=0.5, ls='--', zorder=1); ax.scatter(q.obs, q.pm25, s=8, color='#343434', alpha=0.55, lw=0, zorder=2); ax.set_xlim(lim); ax.set_ylim(lim)
r = np.corrcoef(q.obs, q.pm25)[0, 1]; ax.text(0.97, 0.05, f'n = {len(q)} monitors, {q.city.nunique()} cities\nr = {r:.2f}\nmean difference = {(q.pm25 - q.obs).mean():+.1f} {U}\nRMSE = {np.sqrt(((q.pm25 - q.obs) ** 2).mean()):.1f} {U}', transform=ax.transAxes, va='bottom', ha='right', fontsize=5.5)
ax.set_xticks([0, 4, 8, 12, 16]); ax.set_yticks([0, 4, 8, 12, 16]); ax.set_xlabel(f'EPA monitor, August 2022 mean ({U})'); ax.set_ylabel(f'PM$_{{2.5}}$ product, cell of the monitor ({U})')
for e in ('pdf', 'png'): fig.savefig(B + f'fig/PM_ground.{e}', dpi=400)
