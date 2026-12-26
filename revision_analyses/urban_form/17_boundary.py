"""Vegetation on the two sides of boundaries between HOLC grades (30-m cells; cover of the cell itself); Supplementary Note 6.
Inputs: out/agg/<city>.npz and out/anc/<city>.npz of ../nlcd_comparison (scripts 01 and 02).
For every graded 30-m cell the distance to the nearest cell of each other grade is computed.  A cell of grade a is assigned to the
boundary with grade b if b is the nearest other grade and lies within 510 m.  Sums are kept per city, pair of grades, side and
30-m distance bin, and for all cells of each grade.     Output: out/tables/c13_boundary_bins.csv, c13_grade_means.csv
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import os, sys, numpy as np, pandas as pd
from scipy.ndimage import distance_transform_edt
E15 = config.W15
OUT = config.WORK + 'out/tables/'
cities = [l.strip() for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cities.txt")) if l.strip()]
MAXB = 17; rows, gm = [], []
for city in cities:
    a = np.load(E15 + f"out/agg/{city}.npz"); b = np.load(E15 + f"out/anc/{city}.npz")
    cls = a["cls"].astype(np.float32) / 3600.0; G = b["grade"].astype(np.int8); ok = (b["core"] == 1)
    V = {"tree": cls[:5].sum(0), "shrub": cls[5:7].sum(0), "grass": cls[7], "imp": np.where(b["imp_match"] <= 100, b["imp_match"], np.nan) / 100.0, "tcc": np.where(b["tcc_match"] <= 100, b["tcc_match"], np.nan) / 100.0}
    present = [g for g in (1, 2, 3, 4) if (G == g).any()]
    D = {g: distance_transform_edt(G != g) for g in present}                      # in cells
    for g in present:
        m = (G == g) & ok
        gm.append(dict(city=city, grade=g, n=int(m.sum()), **{k: float(np.nanmean(v[m])) if m.any() else np.nan for k, v in V.items()}))
        others = [h for h in present if h != g]
        if not others: continue
        dd = np.stack([D[h] for h in others]); near = np.argmin(dd, axis=0); dmin = dd.min(axis=0)
        for i, h in enumerate(others):
            sel = m & (near == i) & (dmin <= MAXB)
            if not sel.any(): continue
            bins = np.ceil(dmin[sel] - 1e-6).astype(int)                           # 1 = adjacent cell (0-30 m), 2 = 30-60 m ...
            for bn in range(1, MAXB + 1):
                q = bins == bn
                if not q.any(): continue
                r = dict(city=city, grade=g, other=h, bin=bn, n=int(q.sum()))
                for k, v in V.items():
                    x = v[sel][q]; r[k] = float(np.nansum(x)); r["n_" + k] = int(np.isfinite(x).sum())
                rows.append(r)
    print(city, len(rows), flush=True)
pd.DataFrame(rows).to_csv(OUT + "c13_boundary_bins.csv", index=False); pd.DataFrame(gm).to_csv(OUT + "c13_grade_means.csv", index=False)
