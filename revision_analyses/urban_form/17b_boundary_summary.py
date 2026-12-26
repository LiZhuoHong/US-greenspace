"""Summary of the comparison at HOLC boundaries (table c13_boundary_summary.csv); Supplementary Note 6.
For each pair of grades and each band of distance, the cities with at least 100 cells on each side of the boundary are kept; the difference
between the two sides is averaged over cities (95% interval from the standard error) and set against the difference between the two grades as a whole.
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import pandas as pd, numpy as np
from scipy import stats
T = config.WORK + 'out/tables/'
B = pd.read_csv(T + "c13_boundary_bins.csv"); G = pd.read_csv(T + "c13_grade_means.csv")
print(len(B), B.city.nunique())
def side_mean(d, v, lo, hi):
    q = d[(d.bin >= lo) & (d.bin <= hi)]; return q[v].sum() / max(q["n_" + v].sum(), 1), q["n_" + v].sum()
rows = []
for (city, g, h), d in B.groupby(["city", "grade", "other"]):
    for v in ("tree", "shrub", "grass", "imp", "tcc"):
        for nm, lo, hi in (("0-90", 1, 3), ("30-120", 2, 4), ("0-150", 1, 5), ("0-300", 1, 10), ("300-510", 11, 17)):
            m, n = side_mean(d, v, lo, hi); rows.append(dict(city=city, grade=g, other=h, var=v, band=nm, mean=m, n=n))
S = pd.DataFrame(rows)
gm = G.set_index(["city", "grade"])
out = []
for (hi, lo) in ((1, 2), (2, 3), (3, 4), (1, 3), (2, 4), (1, 4)):
    for v in ("tree", "shrub", "grass", "imp"):
        for band in ("0-90", "30-120", "0-300"):
            a = S[(S.grade == hi) & (S.other == lo) & (S["var"] == v) & (S.band == band) & (S.n >= 100)].set_index("city")["mean"]
            b = S[(S.grade == lo) & (S.other == hi) & (S["var"] == v) & (S.band == band) & (S.n >= 100)].set_index("city")["mean"]
            j = pd.concat([a.rename("hi"), b.rename("lo")], axis=1).dropna(); dlt = j.hi - j.lo
            whole = pd.concat([gm.xs(hi, level="grade")[v].rename("hi"), gm.xs(lo, level="grade")[v].rename("lo")], axis=1).reindex(j.index); wd = whole.hi - whole.lo
            t = stats.ttest_1samp(dlt, 0); w = stats.wilcoxon(dlt)
            out.append(dict(pair="ABCD"[hi - 1] + "|" + "ABCD"[lo - 1], var=v, band=band, cities=len(j), hi=j.hi.mean() * 100, lo=j.lo.mean() * 100, diff=dlt.mean() * 100, ci=1.96 * dlt.std() / np.sqrt(len(j)) * 100, share_pos=(dlt > 0).mean(), p_t=t[1], p_w=w[1], whole_diff=wd.mean() * 100, ratio=dlt.mean() / wd.mean()))
O = pd.DataFrame(out); O.to_csv(T + "c13_boundary_summary.csv", index=False)
pd.set_option("display.width", 250)
print(O[O.band == "0-90"].round(3).to_string(index=False)); print(O[(O.band != "0-90") & (O["var"] == "tree")].round(3).to_string(index=False))
