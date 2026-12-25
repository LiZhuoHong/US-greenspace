"""Campaign dates of the cities of the air temperature analysis, and the gap to the NAIP imagery.

Dates: evening traverse timestamps in the public Heat Watch traverse files (OSF) where the files carry
timestamps (8 cities); otherwise the study date stated in the Heat Watch summary report of the city (OSF).
Asheville: the report prints "August 24, 2023" as study date, the traverse timestamps say 2023-07-24; the
timestamps are used.
Outputs: out/tables/c34_campaign_dates_final.csv, out/tables/c34_dates_rows.tex
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import pandas as pd
E = config.WORK + 'out/tables/'
C = [  # key, label, campaign date, source, OSF project
 ('asheville__nc', 'Asheville, NC', '2023-07-24', 'timestamps', 'mtxy5'), ('atlanta__ga', 'Atlanta, GA', '2021-09-04', 'timestamps', 'r74h2'),
 ('brockton__ma', 'Brockton, MA', '2023-07-26', 'report', 'rk75w'), ('brooklyn__ny', 'Brooklyn, NY', '2022-07-30', 'report', 'c6xjv'),
 ('cedar_rapids__ia', 'Cedar Rapids, IA', '2023-07-22', 'report', 'rbd3q'), ('charlotte__nc', 'Charlotte, NC', '2024-07-14', 'report', '86ume'),
 ('columbus__oh', 'Columbus, OH', '2022-08-12', 'report', 'n7t6x'), ('durham__nc', 'Durham, NC', '2021-07-23', 'timestamps', 'rwjnx'),
 ('jacksonville__fl', 'Jacksonville, FL', '2022-06-18', 'report', 'xpuhk'), ('knoxville__tn', 'Knoxville, TN', '2022-08-27', 'report', 'trn2y'),
 ('little_rock__ar', 'Little Rock, AR', '2023-08-19', 'report', 'vwsh9'), ('lynchburg__va', 'Lynchburg, VA', '2021-07-15', 'timestamps', '3xvmg'),
 ('manhattan__ny', 'Manhattan, NY', '2021-07-24', 'timestamps', 'j6eqr'), ('nashville__tn', 'Nashville, TN', '2022-08-14', 'report', 'msqv7'),
 ('oklahoma_city__ok', 'Oklahoma City, OK', '2023-08-12', 'report', 'e6qfa'), ('omaha__ne', 'Omaha, NE', '2022-08-06', 'report', 'z7xw5'),
 ('philadelphia__pa', 'Philadelphia, PA', '2022-07-30', 'report', '3xts6'),
 ('san_diego__ca', 'San Diego, CA', '2021-09-13', 'timestamps', 'm9g6t'), ('san_francisco__ca', 'San Francisco, CA', '2022-09-02', 'report', 'ktr56'),
 ('spokane__wa', 'Spokane, WA', '2022-07-16', 'report', 'ef9wm'), ('toledo__oh', 'Toledo, OH', '2023-07-27', 'report', 'h7jpb')]
n = pd.read_csv(E + 'city_naip_dates.csv'); n['key'] = n.city.str.lower()
fmt = lambda d: f'{d.day} {d.strftime("%b %Y")}'
rows, tex = [], []
for key, lab, cd, src, osf in C:
    k = n[n.key == key].iloc[0]; c = pd.Timestamp(cd); a, b = pd.Timestamp(k.first_date), pd.Timestamp(k.last_date)
    gaps = [(x - c).days / 30.44 for x in (a, b)]; far = max(gaps, key=abs)
    img = fmt(a) if a == b else (f'{a.day}--{b.day} {b.strftime("%b %Y")}' if (a.year, a.month) == (b.year, b.month) else f'{fmt(a)} to {fmt(b)}')
    rows.append(dict(city=lab, campaign=cd, source=src, osf=osf, naip_first=k.first_date, naip_last=k.last_date, year_shares=k.year_shares, gap_first_mo=round(gaps[0], 1), gap_last_mo=round(gaps[1], 1), max_abs_gap_mo=round(abs(far), 1)))
    tex.append(f'{lab} & {fmt(c)} & {img} & {osf} \\\\')
d = pd.DataFrame(rows); d.to_csv(E + 'c34_campaign_dates_final.csv', index=False); open(E + 'c34_dates_rows.tex', 'w').write('\n'.join(tex) + '\n')
pd.set_option('display.width', 220); print(d.drop(columns=['osf']).to_string(index=False))
cs = pd.to_datetime(d.campaign); print('years', cs.dt.year.value_counts().sort_index().to_dict(), '| earliest in season', cs.dt.strftime('%m-%d').min(), 'latest', cs.dt.strftime('%m-%d').max())
print('max gap months:', d.max_abs_gap_mo.max(), '| cities with all imagery within 12 mo:', int((d.max_abs_gap_mo <= 12).sum()), '| within 24 mo:', int((d.max_abs_gap_mo <= 24).sum()), '| within 28:', int((d.max_abs_gap_mo <= 28).sum()))
print('\n'.join(tex))
