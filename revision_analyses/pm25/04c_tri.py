"""EPA Toxics Release Inventory 2022 (basic data file): industrial facilities that report releases to air.
Per 1-km cell: number of facilities within 2 km, reported air releases (fugitive + stack, all chemicals, lb) within 3 km, distance to the nearest.
Output: out/cells_tri.parquet"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
B = config.WORK
T = pd.read_csv(B + 'ext/tri/tri_2022_us.csv', low_memory=False); T.columns = [c.split('. ', 1)[1] if '. ' in c else c for c in T.columns]
air = [c for c in T.columns if c in ('5.1 - FUGITIVE AIR', '5.2 - STACK AIR')]; print(air, len(T))
T['air'] = T[air].apply(pd.to_numeric, errors='coerce').fillna(0).sum(1) * np.where(T['UNIT OF MEASURE'].astype(str).str.lower().str.startswith('gram'), 1 / 453.6, 1.0)
F = T.groupby('TRIFD').agg(lat=('LATITUDE', 'first'), lon=('LONGITUDE', 'first'), air=('air', 'sum'), sector=('INDUSTRY SECTOR', 'first')).dropna(subset=['lat', 'lon']); F = F[(F.lat > 20) & (F.lat < 52) & (F.lon < -60)]
print('facilities', len(F), 'with air releases', int((F.air > 0).sum()), 'total air releases (million lb)', round(F.air.sum() / 1e6, 1))
C = pd.read_parquet(B + 'out/cells.parquet', columns=['city', 'row', 'col', 'lon', 'lat'])
def xyz(lat, lon):
    la, lo = np.deg2rad(lat), np.deg2rad(lon); return 6371.0 * np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
Fa = F[F.air > 0]; tr = cKDTree(xyz(Fa.lat.values, Fa.lon.values)); P = xyz(C.lat.values, C.lon.values)
d, _ = tr.query(P); C['tri_dist_km'] = d; nb2 = tr.query_ball_point(P, 2.0); nb3 = tr.query_ball_point(P, 3.0); a = Fa.air.values
C['tri_n_2km'] = [len(x) for x in nb2]; C['tri_air_3km'] = [a[x].sum() if x else 0.0 for x in nb3]
C.drop(columns=['lon', 'lat']).to_parquet(B + 'out/cells_tri.parquet'); print(C[['tri_dist_km', 'tri_n_2km', 'tri_air_3km']].describe().round(2)); print('cells with a facility within 2 km: %.1f%%' % (100 * (C.tri_n_2km > 0).mean()))
Fa.to_parquet(B + 'out/tri_facilities.parquet')
