"""Independent ground observations (Supplementary Note 8; Supplementary Table 21a; Extended Data Fig. 4):
the PM2.5 product against EPA AQS monitors (units, scale factor, accuracy between and within cities).
The table of monitors written here (out/ground_points.parquet) is the input of 09b_ground_specs.py.
Outputs: out/ground_points.parquet, out/tables/ground_accuracy.csv, ground_denver.csv, ground_within_city.csv"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import os, sys, glob, numpy as np, pandas as pd, netCDF4
B = config.WORK; os.makedirs(B + 'out/tables', exist_ok=True)
C = pd.read_parquet(B + 'out/cells.parquet'); C = C[(C.pm25_raw >= 1) & (C.pm25_raw <= 1000)]
G = pd.read_parquet(B + 'out/cells_met_ghap.parquet'); G['ghap_v2_2022jja'] = G[['ghap_v2_202206', 'ghap_v2_202207', 'ghap_v2_202208']].mean(axis=1, skipna=False)
cov = pd.concat([pd.read_parquet(f).assign(city=os.path.basename(f)[:-8]) for f in glob.glob(B + 'out/cov/*.parquet')], ignore_index=True)
CELL = C.merge(G, on=['city', 'row', 'col'], how='left').merge(cov, on=['city', 'row', 'col'], how='left').merge(pd.read_parquet(B + 'out/cells_elev.parquet'), on=['city', 'row', 'col'], how='left').merge(pd.read_parquet(B + 'out/cells_tri.parquet'), on=['city', 'row', 'col'], how='left')
PV = pd.read_parquet(B + 'out/points_veg.parquet')

def locate(df):               # cell of the study grid that contains each point
    df = df.copy(); df['row'] = -1; df['col'] = -1; df['cellcity'] = None
    for c, g in C.groupby('city'):
        w, e, s, n = g.west.min(), g.east.max(), g.south.min(), g.north.max(); m = ((df.lon > w) & (df.lon < e) & (df.lat > s) & (df.lat < n) & df.cellcity.isna()).values
        if not m.any(): continue
        dx = (g.east - g.west).iloc[0]; dy = (g.north - g.south).iloc[0]; col = np.floor((df.lon.values[m] - w) / dx).astype(int) + g.col[g.west == w].iloc[0]; row = np.floor((n - df.lat.values[m]) / dy).astype(int) + g.row[g.north == n].iloc[0]
        ok = pd.MultiIndex.from_arrays([row, col]).isin(pd.MultiIndex.from_frame(g[['row', 'col']])); ix = df.index[m][ok]; df.loc[ix, 'row'] = row[ok]; df.loc[ix, 'col'] = col[ok]; df.loc[ix, 'cellcity'] = c
    return df

# ---------------- EPA AQS
A = pd.read_parquet(B + 'out/aqs_sites.parquet').rename(columns={'site': 'id'}); n_a0 = int((A.n_202208 >= 8).sum()); A = A[(A.n_202208 >= 8) & (A.pm_202208 >= 1.0)].copy(); print('AQS sites with at least 8 daily values in August 2022:', n_a0, '| monthly mean of at least 1 ug/m3 (lower values are instrument artefacts):', len(A)); A['obs'] = A.pm_202208; A['src'] = 'aqs'; A = A.drop(columns=['city', 'row', 'col', 'product_v1_202208'])
# the product (V2, August 2022) at every AQS site of the conterminous US, read from the file
d = netCDF4.Dataset(B + 'ext/ghap/GHAP_PM2.5_M1K_202208_V2.nc'); lat, lon = d['lat'][:], d['lon'][:]; ii = np.rint((90.0 - A.lat.values) / 0.01).astype(int); jj = np.rint((A.lon.values + 180.0) / 0.01).astype(int)    # nominal 0.01-degree grid (see 04_met_ghap.py)
ok = (ii >= 0) & (ii < len(lat)) & (jj >= 0) & (jj < len(lon)); v = np.full(len(A), np.nan); i0, i1, j0, j1 = ii[ok].min(), ii[ok].max() + 1, jj[ok].min(), jj[ok].max() + 1
a = np.ma.filled(d['PM2.5'][i0:i1, j0:j1].astype(float), np.nan); v[ok] = a[ii[ok] - i0, jj[ok] - j0]; A['v2_at_site'] = v
Q = locate(A)[['src', 'id', 'lat', 'lon', 'obs', 'row', 'col', 'cellcity', 'v2_at_site', 'pm_2022jja', 'pm_2022', 'pm_202108', 'n_202208', 'frm_share']]
Q = Q.merge(PV.drop(columns=['lat', 'lon']), on=['src', 'id'], how='left').merge(CELL.rename(columns={'city': 'cellcity'}), on=['cellcity', 'row', 'col'], how='left'); Q['city'] = Q.cellcity.fillna(Q.city)
Q.to_parquet(B + 'out/ground_points.parquet'); R = []

def acc(x, y):
    m = np.isfinite(x) & np.isfinite(y); x, y = x[m], y[m]; return dict(n=int(m.sum()), r=np.corrcoef(x, y)[0, 1], bias=(y - x).mean(), rmse=np.sqrt(((y - x) ** 2).mean()), obs_mean=x.mean(), prod_mean=y.mean(), obs_min=x.min(), obs_max=x.max(), prod_min=y.min(), prod_max=y.max())
def within(df, a, b, minn=5):
    d = df[[a, b, 'city']].dropna(); k = d.groupby('city')[a].transform('size'); d = d[k >= minn]
    if len(d) < 10: return dict(n=len(d), cities=d.city.nunique(), r=np.nan)
    xa = d[a] - d.groupby('city')[a].transform('mean'); xb = d[b] - d.groupby('city')[b].transform('mean'); cm = d.groupby('city')[[a, b]].mean()
    return dict(n=len(d), cities=d.city.nunique(), r=np.corrcoef(xa, xb)[0, 1], rmse=np.sqrt(((xb - xa) ** 2).mean()), sd_obs=xa.std(), sd_prod=xb.std(), r_between=np.corrcoef(cm[a], cm[b])[0, 1])

# ---------------- (1) product against the monitors
for src in ('aqs',):
    q = Q[(Q.src == src) & Q.cellcity.notna()]
    for nm, col, f in (('V1 August 2022 x 0.1 (as analysed, rescaled)', 'pm25', 1.0), ('V1 stored values without the scale factor', 'pm25_raw', 1.0), ('V2 August 2022', 'ghap_v2_202208', 1.0)):
        r = acc(q.obs.values, q[col].values * f); r.update(src=src, product=nm, sample='monitors inside the 1-km cells of the 212 cities', cities=q.city.nunique()); w = within(q, 'obs', col); r.update(within_n=w['n'], within_cities=w['cities'], within_r=w['r'], within_rmse=w.get('rmse'), between_r=w.get('r_between')); R.append(r)
q = Q[Q.src == 'aqs']; r = acc(q.obs.values, q.v2_at_site.values); r.update(src='aqs', product='V2 August 2022', sample='all AQS sites of the conterminous US with at least 8 days'); R.append(r)
T1 = pd.DataFrame(R); T1.to_csv(B + 'out/tables/ground_accuracy.csv', index=False); print(T1[['src', 'product', 'n', 'cities', 'r', 'bias', 'rmse', 'obs_mean', 'prod_mean', 'obs_max', 'prod_max', 'within_n', 'within_cities', 'within_r', 'between_r']].round(3).to_string())
den = Q[(Q.cellcity == 'Denver__CO')][['src', 'id', 'obs', 'pm25', 'pm25_raw', 'ghap_v2_202208', 'pm_2022jja', 'pm_2022']]; den.to_csv(B + 'out/tables/ground_denver.csv', index=False); print(den.groupby('src').agg(n=('obs', 'size'), obs_mean=('obs', 'mean'), obs_min=('obs', 'min'), obs_max=('obs', 'max'), prod_mean=('pm25', 'mean'), prod_min=('pm25', 'min'), prod_max=('pm25', 'max')).round(2))

# agreement within cities when the cities with at least three monitors are included
R = {}
a = Q[(Q.src == 'aqs') & Q.cellcity.notna() & Q.pm25.notna()].copy(); a = a[a.groupby('city').obs.transform('size') >= 3]; wd = lambda d, c: d[c] - d.groupby('city')[c].transform('mean')
R.update(aqs3_cities=a.city.nunique(), aqs3_n=len(a), aqs3_within_r_v1=np.corrcoef(wd(a, 'obs'), wd(a, 'pm25'))[0, 1]); a2 = a.dropna(subset=['ghap_v2_202208']); R.update(aqs3_within_r_v2=np.corrcoef(wd(a2, 'obs'), wd(a2, 'ghap_v2_202208'))[0, 1])
pd.Series(R).round(4).to_csv(B + 'out/tables/ground_within_city.csv', header=['value']); print(pd.Series(R).round(3).to_string())
