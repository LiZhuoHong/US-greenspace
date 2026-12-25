"""EPA AQS daily PM2.5 (parameter 88101: FRM/FEM; 88502: other continuous/speciation-grade monitors), 2021-2023.
Means per monitoring site for August 2022 and other periods; sites located in a 1-km cell of the study grid are flagged.
Output: out/aqs_sites.parquet"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import zipfile, io, numpy as np, pandas as pd
B = config.WORK
fr = []
for y in (2021, 2022, 2023):
    for p in (88101, 88502):
        z = zipfile.ZipFile(B + f'ext/aqs/daily_{p}_{y}.zip'); parts = []
        for D in pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), low_memory=False, chunksize=200000,
                usecols=['State Code', 'County Code', 'Site Num', 'Parameter Code', 'Latitude', 'Longitude', 'Sample Duration', 'Date Local', 'Arithmetic Mean', 'Event Type']):
            D = D[D['Sample Duration'].isin(['24 HOUR', '24-HR BLK AVG'])]; D = D[D['Event Type'].isin(['None', 'Included']) | D['Event Type'].isna()]
            D['site'] = D['State Code'].astype(str).str.zfill(2) + '-' + D['County Code'].astype(str).str.zfill(3) + '-' + D['Site Num'].astype(str).str.zfill(4)
            parts.append(D.groupby(['site', 'Parameter Code', 'Date Local'], as_index=False).agg(s=('Arithmetic Mean', 'sum'), k=('Arithmetic Mean', 'size'), lat=('Latitude', 'first'), lon=('Longitude', 'first')))
        d = pd.concat(parts).groupby(['site', 'Parameter Code', 'Date Local'], as_index=False).agg(s=('s', 'sum'), k=('k', 'sum'), lat=('lat', 'first'), lon=('lon', 'first')); d['v'] = d.s / d.k
        fr.append(d.drop(columns=['s', 'k'])); print(y, p, len(d), flush=True); del z
d1 = pd.concat(fr, ignore_index=True); d1['date'] = pd.to_datetime(d1['Date Local']); d1['ym'] = d1.date.dt.strftime('%Y%m')
d1 = d1.sort_values('Parameter Code').drop_duplicates(['site', 'date']); d1['frm'] = d1['Parameter Code'] == 88101
S = d1.groupby('site').agg(lat=('lat', 'first'), lon=('lon', 'first'), frm_share=('frm', 'mean'))
for tag, m in (('202208', d1.ym == '202208'), ('2022jja', d1.ym.isin(['202206', '202207', '202208'])), ('202206', d1.ym == '202206'), ('202207', d1.ym == '202207'), ('202108', d1.ym == '202108'), ('202308', d1.ym == '202308'), ('2022', d1.ym.str[:4] == '2022')):
    g = d1[m].groupby('site').v.agg(['mean', 'count']); S['pm_' + tag] = g['mean']; S['n_' + tag] = g['count']
S = S.reset_index()
C = pd.read_parquet(B + 'out/cells.parquet', columns=['city', 'row', 'col', 'west', 'east', 'south', 'north', 'pm25'])
S['city'] = None; S['row'] = -1; S['col'] = -1
for c, g in C.groupby('city'):
    w, e, s, n = g.west.min(), g.east.max(), g.south.min(), g.north.max(); m = (S.lon > w) & (S.lon < e) & (S.lat > s) & (S.lat < n)
    if not m.any(): continue
    dx = (g.east - g.west).iloc[0]; dy = (g.north - g.south).iloc[0]; col = np.floor((S.lon[m] - w) / dx).astype(int) + g.col[g.west == w].iloc[0]; row = np.floor((n - S.lat[m]) / dy).astype(int) + g.row[g.north == n].iloc[0]
    ok = pd.MultiIndex.from_arrays([row, col]).isin(pd.MultiIndex.from_frame(g[['row', 'col']])); idx = S.index[m][ok]
    new = S.loc[idx, 'city'].isna(); idx = idx[new.values]; S.loc[idx, 'city'] = c; S.loc[idx, 'row'] = row[ok][new.values].values; S.loc[idx, 'col'] = col[ok][new.values].values
S = S.merge(C[['city', 'row', 'col', 'pm25']].rename(columns={'pm25': 'product_v1_202208'}), on=['city', 'row', 'col'], how='left'); S.to_parquet(B + 'out/aqs_sites.parquet')
q = S[S.city.notna() & (S.n_202208 >= 8)]; print('sites total', len(S), '| with >=8 days in Aug 2022:', int((S.n_202208 >= 8).sum()), '| in study cells:', len(q), 'cities', q.city.nunique())
print(q.groupby('city').size().sort_values(ascending=False).head(12)); m = q.product_v1_202208 < 100
print('product vs monitors (Aug 2022): r = %.3f, bias = %.2f, RMSE = %.2f, n = %d' % (np.corrcoef(q.pm_202208[m], q.product_v1_202208[m])[0, 1], (q.product_v1_202208[m] - q.pm_202208[m]).mean(), np.sqrt(((q.product_v1_202208[m] - q.pm_202208[m]) ** 2).mean()), m.sum()))
print(q[q.city == 'Denver__CO'][['site', 'pm_202208', 'n_202208', 'product_v1_202208', 'pm_2022jja', 'pm_2022']].round(2).to_string())
print('monitor Aug 2022 mean: min %.1f max %.1f median %.1f' % (q.pm_202208.min(), q.pm_202208.max(), q.pm_202208.median()))
