"""Covariates of the 1-km PM2.5 grid cells of one city (emission proxies, urban form, socioeconomic composition).

usage: 03_covariates.py <city>      -> out/cov/<city>.parquet  (one row per cell of cells.parquet)

Sources (all read-only):
  roads, railways, industrial land use   OpenStreetMap (Geofabrik extract of 2025-10-19), state shapefiles
  buildings                              FEMA USA Structures (occupancy class, footprint area, height)
  impervious / developed land            NLCD (30 m) of the city
  night-time light                       SDGSAT-1 (10 m panchromatic, HDR band) aligned to the NAIP quads
  points of interest                     OpenStreetMap POIs per quad
  population, housing                    2020 census blocks
  income, education, HOLC grade          block table of the manuscript
Road and rail lengths are also summed over the 5 x 5 cells around each cell (about 2.5 km) to describe nearby sources.
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import sys, os, glob, warnings
import numpy as np, pandas as pd, geopandas as gpd, pyogrio, shapely, rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
warnings.filterwarnings('ignore')
city = sys.argv[1]
HR = config.DATA; DB = config.BASE; P = config.BUILT
B = config.WORK; os.makedirs(B + 'out/cov', exist_ok=True)
if os.path.exists(B + f'out/cov/{city}.parquet'): print('exists'); sys.exit(0)
C = pd.read_parquet(B + 'out/cells.parquet'); C = C[C.city == city].reset_index(drop=True)
with rasterio.open(f'{HR}/Redlining_city_tile/{city}/{city}_pm25.tif') as s: tr = s.transform; nr, nc = s.shape
dx, dy = tr.a, -tr.e; PAD = 3; W0, N0 = tr.c - PAD * dx, tr.f + PAD * dy; NR, NC = nr + 2 * PAD, nc + 2 * PAD     # padded grid
E0, S0 = W0 + NC * dx, N0 - NR * dy; lat0 = (N0 + S0) / 2; KX, KY = 111.320 * np.cos(np.deg2rad(lat0)), 110.574; cell_km2 = dx * KX * dy * KY
def rc(lon, lat):
    c = np.floor((np.asarray(lon) - W0) / dx).astype(int); r = np.floor((N0 - np.asarray(lat)) / dy).astype(int); ok = (c >= 0) & (c < NC) & (r >= 0) & (r < NR); return r, c, ok
def grid_sum(lon, lat, w):
    r, c, ok = rc(lon, lat); g = np.zeros((NR, NC)); np.add.at(g, (r[ok], c[ok]), np.asarray(w, float)[ok]); return g
def focal(g, k=2):
    p = np.pad(g, k); return sum(p[i:i + NR, j:j + NC] for i in range(2 * k + 1) for j in range(2 * k + 1))
def at(g): return g[C.row.values + PAD, C.col.values + PAD]
out = C[['city', 'row', 'col']].copy(); out['cell_km2'] = cell_km2
bbox = (W0, S0, E0, N0)

# ------------------------------------------------------------------ roads, railways, industrial land use (OSM)
SB = pd.read_csv(B + 'out/osm_state_bounds.csv'); SB = SB[SB.st.str.len() == 2]; SB = SB[(SB.w < E0) & (SB.e > W0) & (SB.s < N0) & (SB.n > S0)]
def line_len(g, cls=None):
    """length (km) of line geometries per padded cell; long segments are cut to <= 50 m first"""
    if len(g) == 0: return np.zeros((NR, NC))
    geo = shapely.segmentize(g.geometry.values, 0.0005); xy, idx = shapely.get_coordinates(geo, return_index=True)
    same = idx[1:] == idx[:-1]; a, b = xy[:-1][same], xy[1:][same]
    L = np.hypot((b[:, 0] - a[:, 0]) * KX, (b[:, 1] - a[:, 1]) * KY); return grid_sum((a[:, 0] + b[:, 0]) / 2, (a[:, 1] + b[:, 1]) / 2, L)
HWY = {'motorway', 'motorway_link', 'trunk', 'trunk_link'}; ART = {'primary', 'primary_link', 'secondary', 'secondary_link'}; LOC = {'tertiary', 'tertiary_link', 'residential', 'unclassified', 'living_street', 'service'}
G = {k: np.zeros((NR, NC)) for k in ('hwy', 'art', 'loc', 'rail', 'ind')}; hw_pts = []
for st in SB.st:
    r = pyogrio.read_dataframe(f'{DB}/Openstreemap/{st}/gis_osm_roads_free_1.shp', bbox=bbox, columns=['fclass'])
    for k, S in (('hwy', HWY), ('art', ART), ('loc', LOC)):
        q = r[r.fclass.isin(S)]; G[k] += line_len(q)
        if k == 'hwy' and len(q): hw_pts.append(shapely.get_coordinates(shapely.segmentize(q.geometry.values, 0.001)))
    f = f'{DB}/Openstreemap/{st}/gis_osm_railways_free_1.shp'
    if os.path.exists(f):
        r = pyogrio.read_dataframe(f, bbox=bbox, columns=['fclass']); G['rail'] += line_len(r[r.fclass == 'rail'])
    f = f'{DB}/Openstreemap/{st}/gis_osm_landuse_a_free_1.shp'
    if os.path.exists(f):
        r = pyogrio.read_dataframe(f, bbox=bbox, columns=['fclass']); r = r[r.fclass.isin(['industrial', 'quarry'])]
        if len(r):   # area by a 50-m point lattice
            xs = np.arange(W0 + dx / 44, E0, dx / 22); ys = np.arange(S0 + dy / 44, N0, dy / 22); X, Y = np.meshgrid(xs, ys); u = shapely.union_all(shapely.make_valid(r.geometry.values)); shapely.prepare(u)
            inside = shapely.contains_xy(u, X.ravel(), Y.ravel()); G['ind'] += grid_sum(X.ravel()[inside], Y.ravel()[inside], np.full(inside.sum(), 1 / 484.0))
for k in ('hwy', 'art', 'loc', 'rail'):
    out[f'{k}_km'] = at(G[k]) / cell_km2; out[f'{k}_km_5x5'] = at(focal(G[k])) / (25 * cell_km2)
out['osm_industrial'] = np.clip(at(G['ind']), 0, 1); out['osm_industrial_5x5'] = np.clip(at(focal(G['ind'])) / 25, 0, 1)
if hw_pts:
    from scipy.spatial import cKDTree
    h = np.vstack(hw_pts); t = cKDTree(np.c_[h[:, 0] * KX, h[:, 1] * KY]); out['dist_hwy_km'] = t.query(np.c_[C.lon * KX, C.lat * KY])[0]
else: out['dist_hwy_km'] = np.nan

# ------------------------------------------------------------------ buildings (USA Structures)
f = f'{HR}/Redlining_city_tile/{city}/BuildingFunction/{city}_building.shp'
b = pyogrio.read_dataframe(f, bbox=bbox, columns=['OCC_CLS', 'HEIGHT', 'SQMETERS', 'LONGITUDE', 'LATITUDE'], read_geometry=False)
b = b[np.isfinite(b.SQMETERS) & (b.SQMETERS > 0)]
A = lambda m, w=None: at(grid_sum(b.LONGITUDE[m], b.LATITUDE[m], (b.SQMETERS if w is None else w)[m]))
allm = np.ones(len(b), bool); tot = A(allm); out['bld_cover'] = np.clip(tot / (cell_km2 * 1e6), 0, 1); out['bld_n_km2'] = at(grid_sum(b.LONGITUDE, b.LATITUDE, np.ones(len(b)))) / cell_km2
for k, v in (('ind', 'Industrial'), ('com', 'Commercial'), ('res', 'Residential')): out[f'bld_{k}_cover'] = np.clip(A((b.OCC_CLS == v).values) / (cell_km2 * 1e6), 0, 1)
hm = (b.HEIGHT > 0).values; ha = A(hm); out['bld_height'] = np.where(ha > 0, A(hm, b.HEIGHT * b.SQMETERS) / np.where(ha > 0, ha, 1), np.nan); out['bld_height_share'] = np.where(tot > 0, ha / np.where(tot > 0, tot, 1), np.nan)
out['bld_volume'] = A(hm, b.HEIGHT * b.SQMETERS) / (cell_km2 * 1e6)        # m3 of building per m2 of land, where height is known

# ------------------------------------------------------------------ NLCD: imperviousness index and developed classes
SUB = 36; dst_tr = rasterio.Affine(dx / SUB, 0, tr.c, 0, -dy / SUB, tr.f); dst = np.zeros((nr * SUB, nc * SUB), 'uint8')
with rasterio.open(f'{HR}/Redlining_city_tile/{city}/{city}_NLCD2024.tif') as s:
    reproject(rasterio.band(s, 1), dst, dst_transform=dst_tr, dst_crs='EPSG:4326', resampling=Resampling.nearest, dst_nodata=0)
blk = dst.reshape(nr, SUB, nc, SUB); valid = (blk > 0).mean((1, 3))
def frac(v): return np.where(valid > 0.5, np.isin(blk, v).mean((1, 3)) / np.where(valid > 0, valid, 1), np.nan)[C.row.values, C.col.values]
imp = sum(w * np.isin(blk, [k]).mean((1, 3)) for k, w in ((21, .10), (22, .35), (23, .65), (24, .90))); out['nlcd_imperv'] = np.where(valid > 0.5, imp / np.where(valid > 0, valid, 1), np.nan)[C.row.values, C.col.values]
out['nlcd_dev_high'] = frac([24]); out['nlcd_dev_medhigh'] = frac([23, 24]); out['nlcd_developed'] = frac([21, 22, 23, 24]); out['nlcd_water'] = frac([11]); out['nlcd_crop'] = frac([81, 82])

# ------------------------------------------------------------------ night-time light and POIs (aligned quads of the building project)
uq = pd.read_csv(P + '/meta/unit_quads.csv'); quads = uq.loc[uq.unit == city, 'quad'].unique()
ns, nn = np.zeros((NR, NC)), np.zeros((NR, NC)); poi = []; hs, hn, pn = np.zeros((NR, NC)), np.zeros((NR, NC)), np.zeros((NR, NC))
for q in quads:
    f1, f2 = f'{P}/aligned/quads/{q}/{q}_ndsm.tif', f'{P}/aligned/quads/{q}/{q}_bldg_id.tif'
    if os.path.exists(f1) and os.path.exists(f2):     # lidar height of building pixels, sampled every 8th pixel (4.8 m)
        with rasterio.open(f1) as s:
            h, w = s.height // 8, s.width // 8; z = s.read(1, out_shape=(h, w), resampling=Resampling.nearest); t = s.transform * s.transform.scale(s.width / w, s.height / h)
        with rasterio.open(f2) as s: bid = s.read(1, out_shape=(h, w), resampling=Resampling.nearest)
        jj, ii = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5); lon = t.c + jj * t.a; lat = t.f + ii * t.e
        pn += grid_sum(lon.ravel(), lat.ravel(), np.ones(lon.size)); m = (bid > 0) & (z != 65535)
        hs += grid_sum(lon[m], lat[m], np.clip(z[m] * 0.1, 0, 200)); hn += grid_sum(lon[m], lat[m], np.ones(m.sum())); del z, bid
    f = f'{P}/aligned/quads/{q}/{q}_ntl_lh.tif'
    if os.path.exists(f):
        with rasterio.open(f) as s:
            h, w = s.height // 32, s.width // 32; a = s.read(3, out_shape=(h, w), resampling=Resampling.average).astype(float); t = s.transform * s.transform.scale(s.width / w, s.height / h)
        jj, ii = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5); lon = t.c + jj * t.a; lat = t.f + ii * t.e; m = np.isfinite(a)
        ns += grid_sum(lon[m], lat[m], a[m]); nn += grid_sum(lon[m], lat[m], np.ones(m.sum()))
    f = f'{P}/aligned/quads/{q}/{q}_poi.parquet'
    if os.path.exists(f):
        p = pd.read_parquet(f, columns=['osm_id', 'channel_name', 'geometry']); xy = shapely.get_coordinates(shapely.from_wkb(p.geometry.values)); p['lon'], p['lat'] = xy[:, 0], xy[:, 1]; poi.append(p[['osm_id', 'channel_name', 'lon', 'lat']])
out['lidar_bld_height'] = at(np.where(hn > 20, hs / np.where(hn > 0, hn, 1), np.nan)); out['lidar_bld_volume'] = at(np.where(pn > 0, hs / np.where(pn > 0, pn, 1), np.nan))     # m3 per m2 of land
out['ntl'] = at(np.where(nn > 0, ns / np.where(nn > 0, nn, 1), np.nan)); out['ntl_cover'] = at(nn) / max(nn.max(), 1)
if poi:
    p = pd.concat(poi).drop_duplicates(['osm_id', 'lon', 'lat']); out['poi_km2'] = at(grid_sum(p.lon, p.lat, np.ones(len(p)))) / cell_km2
else: out['poi_km2'] = np.nan

# ------------------------------------------------------------------ population and housing (2020 census blocks)
try:
    cb = pyogrio.read_dataframe(f'{HR}/Redlining_city_tile/{city}/Census2020/{city}_census.shp', columns=['INTPTLAT20', 'INTPTLON20', 'POP20', 'HOUSING20'], read_geometry=False)
    lo, la = cb.INTPTLON20.astype(float), cb.INTPTLAT20.astype(float); out['pop_km2'] = at(grid_sum(lo, la, cb.POP20.astype(float))) / cell_km2; out['housing_km2'] = at(grid_sum(lo, la, cb.HOUSING20.astype(float))) / cell_km2
except Exception as e:                    # block file without the 2020 population fields: the population of the manuscript's block table is used below
    print('census block file without 2020 fields:', e); out['pop_km2'] = np.nan; out['housing_km2'] = np.nan

# ------------------------------------------------------------------ income, education, HOLC grade (block table of the manuscript)
f = glob.glob(f'{HR}/Redlining_city_tile/{city}/Census2020/*_block-level-GE-city-level-redline.shp')
if f:
    g = pyogrio.read_dataframe(f[0], columns=['grade', 'row_pop_to', 'income_s_1', 'edu_score']); cen = shapely.centroid(g.geometry.values); lo, la = shapely.get_x(cen), shapely.get_y(cen); pw = g.row_pop_to.fillna(0).astype(float).values
    for v in ('income_s_1', 'edu_score'):
        x = g[v].astype(float).values; m = np.isfinite(x) & (x > 0) & (pw > 0); num = at(grid_sum(lo[m], la[m], x[m] * pw[m])); den = at(grid_sum(lo[m], la[m], pw[m])); out[{'income_s_1': 'income', 'edu_score': 'education'}[v]] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    den = at(grid_sum(lo, la, pw)); out['pop_blocks'] = den
    if out['pop_km2'].isna().all(): out['pop_km2'] = den / cell_km2
    for k in 'ABCD': out['holc_' + k] = np.where(den > 0, at(grid_sum(lo[(g.grade == k).values], la[(g.grade == k).values], pw[(g.grade == k).values])) / np.where(den > 0, den, 1), np.nan)
out.to_parquet(B + f'out/cov/{city}.parquet'); print(city, len(out), 'states', list(SB.st), 'quads', len(quads)); print(out.describe().T[['count', 'mean', 'min', 'max']].round(3).to_string())
