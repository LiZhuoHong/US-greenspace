"""The disparity vector of Fig. 4 recomputed after removing from tract exposure the part associated with building coverage and population density (set "form"; within-city regression).  Two further sets add park land within 1 km and distance to the city centre."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import json
import numpy as np, pandas as pd
EXP = config.WORK; T = EXP + "out/tables/"
TR = pd.read_csv(T + "c35_tracts.csv"); CV = pd.read_csv(T + "c35_city.csv")
def vec(d, z):
    lo, hi = z <= np.percentile(z, 20), z >= np.percentile(z, 80); dx, dy = d.edu_n[hi].mean() - d.edu_n[lo].mean(), d.inc_n[hi].mean() - d.inc_n[lo].mean(); return dx, dy
def pat(dx, dy): return ("Inc+" if dy >= 0 else "Inc-") + "/" + ("Edu+" if dx >= 0 else "Edu-")
SETS = {"form": ["ldens", "bcov"], "form_park": ["ldens", "bcov", "park1k", "dist_centre_km"], "park": ["park1k"]}
rows = []
for city, d in TR.groupby("city"):
    d = d.dropna(subset=["park1k", "dist_centre_km", "ldens", "bcov", "tot"])
    if len(d) < 10: continue
    r = dict(city=city, n=len(d)); dx, dy = vec(d, d.tot.values); r.update(dx0=dx, dy0=dy, len0=np.hypot(dx, dy), pat0=pat(dx, dy))
    for k, cov in SETS.items():
        X = np.column_stack([np.ones(len(d))] + [d[c].values for c in cov]); b, *_ = np.linalg.lstsq(X, d.tot.values, rcond=None); res = d.tot.values - X @ b
        dx, dy = vec(d, res); r.update({f"dx_{k}": dx, f"dy_{k}": dy, f"len_{k}": np.hypot(dx, dy), f"pat_{k}": pat(dx, dy), f"r2_{k}": 1 - res.var() / d.tot.values.var()})
    rows.append(r)
A = pd.DataFrame(rows).merge(CV[["city", "pattern_paper"]], on="city", how="left"); A.to_csv(T + "c35_vector_adjusted.csv", index=False)
pd.set_option("display.width", 250)
q = A[A.pattern_paper == "Inc-/Edu-"].sort_values("len0", ascending=False); print(q[["city", "n", "dx0", "dy0", "len0", "pat0", "dx_form", "dy_form", "pat_form", "dx_form_park", "dy_form_park", "len_form_park", "pat_form_park", "r2_form", "r2_form_park", "pat_park"]].round(3).to_string(index=False))
for k in SETS: print(k, "| Inc-/Edu- cities by pattern after adjustment:", q["pat_" + k].value_counts().to_dict(), "| all cities:", A["pat_" + k].value_counts().to_dict())
print("all cities before:", A.pat0.value_counts().to_dict(), "| median length before/after:", round(A.len0.median(), 3), round(A.len_form_park.median(), 3), "| median R2 of the adjustment:", round(A.r2_form_park.median(), 3))
print("Inc-/Edu- cities: mean dy before/after form/after form+park", q.dy0.mean().round(3), q.dy_form.mean().round(3), q.dy_form_park.mean().round(3), "| mean dx", q.dx0.mean().round(3), q.dx_form.mean().round(3), q.dx_form_park.mean().round(3))
json.dump({"inc_edu_minus_after": {k: q["pat_" + k].value_counts().to_dict() for k in SETS}, "all_before": A.pat0.value_counts().to_dict(), "all_after_form_park": A.pat_form_park.value_counts().to_dict()}, open(T + "c35_vector_adjusted.json", "w"), indent=1)
