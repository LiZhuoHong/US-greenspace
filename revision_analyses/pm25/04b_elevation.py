"""Mean elevation of each 1-km cell from the public Terrain Tiles (Mapzen/AWS 'terrarium' PNG, zoom 11, about 50 m).
Tiles are stored in ext/terrain. Output: out/cells_elev.parquet"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import os, io, math, time, urllib.request, numpy as np, pandas as pd
from PIL import Image
B = config.WORK; Z = 11; N = 2 ** Z
C = pd.read_parquet(B + 'out/cells.parquet', columns=['city', 'row', 'col', 'west', 'east', 'south', 'north'])
def tile(x, y):
    f = B + f'ext/terrain/{Z}_{x}_{y}.png'
    if not os.path.exists(f):
        for k in range(4):
            try: open(f, 'wb').write(urllib.request.urlopen(f'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{Z}/{x}/{y}.png', timeout=60).read()); break
            except Exception as e: time.sleep(2 * (k + 1))
    a = np.asarray(Image.open(f).convert('RGB'), float); return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
cache = {}; out = []
fx = lambda lon: (lon + 180) / 360 * N; fy = lambda lat: (1 - np.arcsinh(np.tan(np.deg2rad(lat))) / np.pi) / 2 * N
for c, g in C.groupby('city'):
    x0, x1 = int(fx(g.west.min())), int(fx(g.east.max())); y0, y1 = int(fy(g.north.max())), int(fy(g.south.min()))
    M = np.block([[cache.setdefault((x, y), tile(x, y)) for x in range(x0, x1 + 1)] for y in range(y0, y1 + 1)])
    # sample a 6 x 6 lattice in every cell
    u = (np.arange(6) + .5) / 6; e = np.zeros(len(g)); s = np.zeros(len(g))
    vals = []
    for a in u:
        for b in u:
            lon = g.west.values + a * (g.east.values - g.west.values); lat = g.south.values + b * (g.north.values - g.south.values)
            px = np.clip(((fx(lon) - x0) * 256).astype(int), 0, M.shape[1] - 1); py = np.clip(((fy(lat) - y0) * 256).astype(int), 0, M.shape[0] - 1); vals.append(M[py, px])
    V = np.array(vals); V = np.where(V < -100, np.nan, np.maximum(V, 0)); out.append(g[['city', 'row', 'col']].assign(elev=np.nanmedian(V, 0), elev_sd=np.nanstd(V, 0)))
    if len(cache) > 400: cache.clear()
O = pd.concat(out); O.to_parquet(B + 'out/cells_elev.parquet'); print(O.elev.describe()); print(O.groupby('city').elev.agg(['min', 'max']).assign(r=lambda d: d['max'] - d['min']).sort_values('r').tail(5)); print('tiles', len(os.listdir(B + 'ext/terrain')))
