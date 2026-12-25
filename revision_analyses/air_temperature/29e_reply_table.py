"""LaTeX rows of the 21-city air temperature table (Supplementary Table 13) -> out/tables/c34_reply_rows.tex"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import json, numpy as np, pandas as pd
E = config.WORK + 'out/tables/'
c = pd.read_csv(E + 'c34_city_ci.csv'); g = pd.read_csv(E + 'c34_cooling_by_grade.csv'); n = pd.read_csv(E + 'city_naip_dates.csv')
ST = {"asheville": "NC", "atlanta": "GA", "brockton": "MA", "brooklyn": "NY", "cedar_rapids": "IA", "charlotte": "NC", "columbus": "OH", "durham": "NC",
      "jacksonville": "FL", "knoxville": "TN", "little_rock": "AR", "lynchburg": "VA", "manhattan": "NY", "nashville": "TN", "oklahoma_city": "OK",
      "omaha": "NE", "philadelphia": "PA", "san_diego": "CA", "san_francisco": "CA", "spokane": "WA", "toledo": "OH"}
n['key'] = n.city.str.lower(); g = g[g.n_px > 0]; sd = g.groupby('city').apply(lambda d: np.average(d.T_sd_post, weights=d.n_px))
def m(x, p=2): return '--' if not np.isfinite(x) else ('$-$' if round(x, p) < 0 else '') + ('%.*f' % (p, abs(x)))
def ci(x, lo, hi): return '--' if not np.isfinite(x) else '%s (%s, %s)' % (m(x), m(lo), m(hi))
c['o'] = -c.dT.fillna(-99); rows = []; yrs = []
for _, r in c.sort_values('o').iterrows():
    k = n[n.key == (r.city + '__' + ST[r.city]).lower()].iloc[0]
    y0, y1 = k.first_date[:4], k.last_date[:4]; yr = y0 if y0 == y1 else y0 + '--' + y1[2:]; yrs += [int(y0), int(y1)]
    name = r.city.replace('_', ' ').title() + ', ' + ST[r.city]
    nb = int(sum(r['nblk_' + x] for x in 'ABCD'))
    rows.append(' & '.join([name, yr, '{:,}'.format(nb).replace(',', '{,}')] + [m(r['T_' + x]) for x in 'ABCD'] + [ci(r.dT, r.dT_lo, r.dT_hi), m(r.cool_A), m(r.cool_D), ci(r.dcool, r.dcool_lo, r.dcool_hi), '%.2f' % sd[r.city]]) + ' \\\\')
open(E + 'c34_reply_rows.tex', 'w').write('\n'.join(rows) + '\n')
c['tree_share'] = c[['cool_tree_' + x for x in 'ABCD']].mean(1) / c[['cool_' + x for x in 'ABCD']].mean(1)
neg = c[c.cool_D < 0]; d = c.dropna(subset=['dT'])
print(json.dumps(dict(naip_years=[min(yrs), max(yrs)], tree_gt_half=int((neg.tree_share > 0.5).sum()), n_cooling=len(neg), cedar_lo=float(c[c.city == 'cedar_rapids'].dT_lo.iloc[0]),
     cooler_range=[float(d[d.dT < 0].dT.max()), float(d.dT.min())], warm_small=[float(c[c.city == x].cool_A.iloc[0]) for x in ('brockton', 'lynchburg', 'san_francisco')],
     sd_range=[float(sd.min()), float(sd.median()), float(sd.max())], sandiego=[float(c[c.city == 'san_diego']['cool_' + x].iloc[0]) for x in 'ABCD'])))
print('\n'.join(rows[:3]))
