"""List the outdoor PurpleAir sensors inside the PM2.5 grid of each city (API key read from the environment, never stored).
Output: ext/purpleair/sensors.csv (sensor_index, city, lat, lon, date_created, last_seen)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import os, sys, time, json, urllib.request, urllib.error, pandas as pd
K = os.environ['PA_KEY']; B = config.WORK
D = pd.read_parquet(B + 'out/cells.parquet'); bb = D.groupby('city').agg(w=('west', 'min'), e=('east', 'max'), s=('south', 'min'), n=('north', 'max'))
out = []
for c, r in bb.iterrows():
    u = f'https://api.purpleair.com/v1/sensors?fields=latitude,longitude,date_created,last_seen&location_type=0&max_age=0&nwlng={r.w:.5f}&nwlat={r.n:.5f}&selng={r.e:.5f}&selat={r.s:.5f}'
    for k in range(4):
        try:
            j = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={'X-API-Key': K}), timeout=60)); break
        except urllib.error.HTTPError as e:
            print(c, 'HTTP', e.code, e.read()[:200], flush=True); j = None
            if e.code in (402, 403): sys.exit(1)
            time.sleep(5 * (k + 1))
        except Exception as e:
            print(c, 'ERR', repr(e)[:100], flush=True); j = None; time.sleep(5 * (k + 1))
    if not j: continue
    f = j['fields']; d = pd.DataFrame(j['data'], columns=f); d['city'] = c; out.append(d); print(c, len(d), flush=True); time.sleep(1.1)
S = pd.concat(out, ignore_index=True); S.to_csv(B + 'ext/purpleair/sensors.csv', index=False)
A = S[(S.date_created < 1659312000) & (S.last_seen > 1661990400)]
print('all', len(S), 'unique', S.sensor_index.nunique(), '| active through Aug 2022:', A.sensor_index.nunique(), 'cities', A.city.nunique()); print(A.groupby('city').size().sort_values(ascending=False).head(15))
