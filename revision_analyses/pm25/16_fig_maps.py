"""Figure: Denver as an example of the 1-km data behind the PM2.5 analysis: the product with the ground monitors on the same colour
scale, tree cover, and four of the covariates (Supplementary Fig. 30)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import sys, os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import nature_style as ns
B = config.WORK; CITY = sys.argv[1] if len(sys.argv) > 1 else 'Denver__CO'
A = pd.read_parquet(B + 'out/cells_all.parquet'); d = A[A.city == CITY].copy(); Q = pd.read_parquet(B + 'out/ground_points.parquet'); T = pd.read_parquet(B + 'out/tri_facilities.parquet')
r0, c0 = int(d.row.min()), int(d.col.min()); nr, nc = int(d.row.max()) - r0 + 1, int(d.col.max()) - c0 + 1
west, north = d.west.min(), d.north.max(); dx = (d.east - d.west).median(); dy = (d.north - d.south).median(); ext = [west, west + nc * dx, north - nr * dy, north]
def grid(col):
    g = np.full((nr, nc), np.nan); g[(d.row - r0).astype(int), (d.col - c0).astype(int)] = d[col].values; return g
greens = LinearSegmentedColormap.from_list('g', ['#f7f7f2', '#cfe6a8', ns.C_TREE, '#2f6b1f']); purp = LinearSegmentedColormap.from_list('p', ['#f7f7f2', '#d9c2d3', '#b07aa1', '#5b2a56']); warm = 'YlOrRd'
d['tree_pct'] = d.f_tree * 100; d['hwy'] = d.hwy_km_5x5; d['ind'] = d.osm_industrial_5x5 * 100; d['vol'] = d.lidar_bld_volume; d['imp'] = d.nlcd_imperv * (100 if d.nlcd_imperv.max() <= 1.5 else 1)
panels = [('pm25', 'PM$_{2.5}$ product and monitors, August 2022', 'µg m$^{-3}$', warm, (4, 13)), ('tree_pct', 'Tree cover', '%', greens, (0, None)), ('hwy', 'Motorways and trunk roads within 2.5 km', 'km km$^{-2}$', purp, (0, None)),
          ('ind', 'Industrial land within 2.5 km', '%', purp, (0, None)), ('vol', 'Building volume (lidar)', 'm$^{3}$ m$^{-2}$', purp, (0, None)), ('imp', 'Impervious surface', '%', purp, (0, 100))]
asp = 1 / np.cos(np.radians(d.lat.mean())); h = ns.W2 / 3 * 0.86 * (nr * dy * asp) / (nc * dx)
plt.rcParams['figure.constrained_layout.use'] = False
fig, axs = plt.subplots(2, 3, figsize=(ns.W2, 2 * h + 26 * ns.MM)); fig.subplots_adjust(left=0.01, right=0.99, top=0.955, bottom=0.085, wspace=0.05, hspace=0.34)
for ax, (col, title, unit, cmap, (v0, v1)), letter in zip(axs.ravel(), panels, 'abcdef'):
    g = grid(col); v1 = v1 if v1 is not None else np.nanpercentile(g, 98); norm = Normalize(v0, v1); im = ax.imshow(g, extent=ext, cmap=cmap, norm=norm, interpolation='nearest', aspect=asp); ax.set_facecolor('#e6e6e6')
    if col == 'pm25':
        q = Q[(Q.lon_x > ext[0]) & (Q.lon_x < ext[1]) & (Q.lat_x > ext[2]) & (Q.lat_x < ext[3])]
        for src, mk, s in (('pa', 'o', 11), ('aqs', 's', 26)): x = q[q.src == src]; ax.scatter(x.lon_x, x.lat_x, c=x.obs, cmap=cmap, norm=norm, marker=mk, s=s, edgecolor='black', lw=0.5, zorder=3, label={'pa': 'PurpleAir sensor (n = %d)' % len(x), 'aqs': 'EPA monitor (n = %d)' % len(x)}[src])
        ax.legend(frameon=True, framealpha=0.9, edgecolor='none', fontsize=5.5, loc='lower left', handletextpad=0.2, borderpad=0.3)
    if col == 'ind':
        t = T[(T.lon > ext[0]) & (T.lon < ext[1]) & (T.lat > ext[2]) & (T.lat < ext[3]) & (T.air > 0)]
        if len(t): ax.scatter(t.lon, t.lat, s=7, marker='^', color='black', lw=0, zorder=3, label='Facility reporting air releases (n = %d)' % len(t)); ax.legend(frameon=True, framealpha=0.9, edgecolor='none', fontsize=5.5, loc='lower left', handletextpad=0.2, borderpad=0.3)
    ns.frame(ax); ns.tag(ax, letter, title); cax = ax.inset_axes([0.18, -0.075, 0.64, 0.035]); cb = fig.colorbar(im, cax=cax, orientation='horizontal', extend='max' if col not in ('imp',) else 'neither'); cb.set_label(unit, fontsize=6, labelpad=1); cb.ax.tick_params(labelsize=5.5, length=2); cb.outline.set_linewidth(0.4)
km = 5 / (111.2 * np.cos(np.radians(d.lat.mean()))); ax = axs[0, 0]; x0 = ext[1] - km - 0.01; y0 = ext[2] + 0.012; ax.plot([x0, x0 + km], [y0, y0], color='black', lw=1.2); ax.text(x0 + km / 2, y0 + 0.004, '5 km', ha='center', va='bottom', fontsize=6)
nm = CITY.split('__')[0]
fig.set_layout_engine('none')
for e in ('pdf', 'png'): fig.savefig(B + f'fig/PM_maps_{nm}.{e}', dpi=400)
print('saved', nm, nr, nc, len(d), T.columns.tolist())
