"""Where does EnviroAtlas vegetation sit in the NLCD legend?  Same question as the main analysis,
asked of an independent 1-m map, on exactly the same 30-m pixels (city core, fully covered by both maps)."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import os, glob, json
import numpy as np
EXP = config.W15
NAT, DEV = [41, 42, 43, 52, 71], [21, 22, 23, 24]
MUL = {"tree": [40, 82, 91], "shrub": [52], "grass": [70, 92]}
tot = {m: {k: np.zeros(3) for k in ("veg", "tree", "shrub", "grass")} for m in ("ours", "mulc")}   # all, in NAT, in DEV
rows, npx = [], 0
for f in sorted(glob.glob(EXP + "out/mulc/*.npz")):
    z = np.load(f); base = os.path.basename(f)[:-4]; comm = base.split("__")[-1]; city = base[:-(len(comm) + 2)]
    a = np.load(EXP + f"out/anc/{city}.npz"); g = np.load(EXP + f"out/agg/{city}.npz")
    assert int(z["row0"]) == int(g["row0"]) and int(z["col0"]) == int(g["col0"]) and z["nvalid"].shape == a["lc_match"].shape, city
    nv = z["nvalid"].astype(float); ok = (nv >= 890) & (a["core"] > 0)
    if ok.sum() < 500: continue
    lc = a["lc_match"]; codes = list(z["mulc_codes"])
    mc = {k: sum(z["mulc_counts"][codes.index(c)].astype(float) for c in v) for k, v in MUL.items()}
    oc = {"tree": z["our_counts"][:5].astype(float).sum(0), "shrub": z["our_counts"][5:7].astype(float).sum(0), "grass": z["our_counts"][7].astype(float)}
    for m, cc in (("ours", oc), ("mulc", mc)):
        cc["veg"] = cc["tree"] + cc["shrub"] + cc["grass"]
        for k in tot[m]:
            v = np.where(ok, cc[k], 0)
            tot[m][k] += [v.sum(), v[np.isin(lc, NAT)].sum(), v[np.isin(lc, DEV)].sum()]
    npx += int(ok.sum())
    rows.append((city, comm, int(ok.sum())))
out = {"n_pixels": npx, "n_pairs": len(rows), "area_km2": npx * 9e-4}
for m in tot:
    for k, v in tot[m].items():
        out[f"{m}_{k}_km2"] = v[0] / 1e6; out[f"{m}_{k}_outside_nat_pct"] = 100 * (1 - v[1] / v[0]); out[f"{m}_{k}_in_dev_pct"] = 100 * v[2] / v[0]
json.dump(out, open(EXP + "out/tables/enviroatlas_vs_nlcd.json", "w"), indent=1)
print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in out.items()}, indent=1))
