"""Meteorology (gridMET, August 2022 means) and other periods of the PM2.5 product at the centres of the 1-km cells.
Output: out/cells_met_ghap.parquet"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import glob, os, numpy as np, pandas as pd, xarray as xr, netCDF4
B = config.WORK; GM = config.BUILT + '/raw/gridmet/'
C = pd.read_parquet(B + 'out/cells.parquet', columns=['city', 'row', 'col', 'lon', 'lat', 'pm25']); O = C[['city', 'row', 'col']].copy()
def gm(path):
    d = xr.open_dataset(path); v = list(d.data_vars)[0]; a = d[v].sel(day=slice('2022-08-01', '2022-08-31')); return a
def pick(a2):   # a2: DataArray (lat, lon)
    return a2.sel(lat=xr.DataArray(C.lat.values, dims='p'), lon=xr.DataArray(C.lon.values, dims='p'), method='nearest').values
for k, p in (('tmax', GM + 'tmmx_2022.nc'), ('tmin', GM + 'tmmn_2022.nc'), ('wind', B + 'ext/gridmet/vs_2022.nc'), ('rhmax', B + 'ext/gridmet/rmax_2022.nc'), ('rhmin', B + 'ext/gridmet/rmin_2022.nc'), ('sph', B + 'ext/gridmet/sph_2022.nc')):
    O['met_' + k] = pick(gm(p).mean('day')); print(k, O['met_' + k].describe()[['mean', 'min', 'max']].round(2).tolist(), flush=True)
O['met_precip'] = pick(gm(B + 'ext/gridmet/pr_2022.nc').sum('day'))
th, vs = gm(B + 'ext/gridmet/th_2022.nc'), gm(B + 'ext/gridmet/vs_2022.nc'); u = (-vs * np.sin(np.deg2rad(th))).mean('day'); v = (-vs * np.cos(np.deg2rad(th))).mean('day')
O['met_u'], O['met_v'] = pick(u), pick(v)      # mean wind vector (towards east, towards north), m/s
for f in sorted(glob.glob(B + 'ext/ghap/GHAP_PM2.5_*_V2.nc')):
    tag = os.path.basename(f).split('_')[3]; d = netCDF4.Dataset(f); var = d['PM2.5']
    # The grid is 0.01 degree with nodes at multiples of 0.01 starting at 90N, 180W (18000 x 36000). The coordinate arrays stored in the
    # file are single-precision and their step is not exactly 0.01 (the error reaches several cells at mid-latitudes), so the index is
    # computed from the nominal grid. The cell centres of the study grid fall on these nodes (checked: largest fractional index 0.0004).
    ii = np.rint((90.0 - C.lat.values) / 0.01).astype(int); jj = np.rint((C.lon.values + 180.0) / 0.01).astype(int)
    i0, i1, j0, j1 = ii.min(), ii.max() + 1, jj.min(), jj.max() + 1; a = np.ma.filled(var[i0:i1, j0:j1].astype(float), np.nan); O['ghap_v2_' + tag] = a[ii - i0, jj - j0]
    x = O['ghap_v2_' + tag]; m = x.notna() & (C.pm25 < 100); print(tag, 'units', getattr(var, 'units', '?'), 'scale', getattr(var, 'scale_factor', None), 'range', round(x.min(), 2), round(x.max(), 2), 'r with submitted values', round(np.corrcoef(x[m], C.pm25[m])[0, 1], 4), 'mean diff', round((x[m] - C.pm25[m]).mean(), 3), flush=True)
O.to_parquet(B + 'out/cells_met_ghap.parquet'); print(O.describe().T[['count', 'mean', 'min', 'max']].round(2).to_string())
