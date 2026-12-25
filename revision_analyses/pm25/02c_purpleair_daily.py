"""PurpleAir history for August 2022 (UTC) of the outdoor sensors located in a PM2.5 grid cell.
Daily averages of August 2022 (for completeness and quality control); see 02b for the monthly pass.
The API key is read from the environment and never stored. Output: ext/purpleair/monthly_202208.csv, daily_202208.csv (appended, resumable)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import os, sys, time, json, urllib.request, urllib.error, numpy as np, pandas as pd
K = os.environ['PA_KEY']; B = config.WORK; T0, T1 = 1659312000, 1661990400
S = pd.read_csv(B + 'ext/purpleair/sensors.csv'); S = S[(S.date_created < T0) & (S.last_seen > T0)]
C = pd.read_parquet(B + 'out/cells.parquet', columns=['city', 'row', 'col', 'west', 'east', 'south', 'north'])
keep = []
for c, s in S.groupby('city'):
    g = C[C.city == c]; dx = (g.east - g.west).iloc[0]; dy = (g.north - g.south).iloc[0]; w0, n0 = g.west.min(), g.north.max()
    col = np.floor((s.longitude - w0) / dx).astype(int) + g.col[g.west == w0].iloc[0]; row = np.floor((n0 - s.latitude) / dy).astype(int) + g.row[g.north == n0].iloc[0]
    m = pd.MultiIndex.from_arrays([row, col]).isin(pd.MultiIndex.from_frame(g[['row', 'col']])); keep.append(s[m].assign(row=row[m].values, col=col[m].values))
S = pd.concat(keep).drop_duplicates('sensor_index'); S.to_csv(B + 'ext/purpleair/sensors_in_cells.csv', index=False)
order = S.groupby('city').size().sort_values().index; S = S.set_index('city').loc[order].reset_index(); print('sensors in cells', len(S), 'cities', S.city.nunique(), flush=True)
F = 'pm2.5_cf_1_a,pm2.5_cf_1_b,pm2.5_atm_a,pm2.5_atm_b,humidity,temperature'
def get(i, avg):
    u = f'https://api.purpleair.com/v1/sensors/{i}/history?start_timestamp={T0}&end_timestamp={T1}&average={avg}&fields={F}'
    for k in range(5):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={'X-API-Key': K}), timeout=60))
        except urllib.error.HTTPError as e:
            body = e.read()[:200]
            if e.code in (402, 403): print('STOP', e.code, body, flush=True); return 'STOP'
            if e.code == 404: return None
            time.sleep(3 * (k + 1))
        except Exception as e: time.sleep(3 * (k + 1))
    return None
# daily pass only; argv[1] = 'fwd' or 'rev' (order of the sensors); the list of finished sensors is re-read before every request,
# so that two processes working from both ends do not repeat each other
avg, name = 1440, 'daily'; fn = B + f'ext/purpleair/{name}_202208_{sys.argv[1]}.csv'; log = B + f'ext/purpleair/{name}_done.txt'; n = 0
ids = list(S.sensor_index) if sys.argv[1] == 'fwd' else list(S.sensor_index)[::-1]
for i in ids:
    done = set(int(x) for x in open(log).read().split()) if os.path.exists(log) else set()
    if i in done: continue
    open(log, 'a').write(f'{i}\n'); j = get(i, avg)
    if j == 'STOP': print('stopped after', n, flush=True); sys.exit(1)
    if j and j.get('data'):
        d = pd.DataFrame(j['data'], columns=j['fields']); d.insert(0, 'sensor_index', i); d.to_csv(fn, mode='a', header=not os.path.exists(fn), index=False)
    n += 1
    if n % 200 == 0: print(name, sys.argv[1], n, flush=True)
    time.sleep(0.55)
print('daily pass finished', sys.argv[1], n, flush=True)
