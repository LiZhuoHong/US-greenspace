"""Pooled analysis of the household-level exposure (Supplementary Note 9; Supplementary Table 25)."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import glob, json, os, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
EXP = config.WORK; OUT = EXP + "out/tables/"
files = sorted(glob.glob(EXP + "out/household/*__*.csv")); D = pd.concat([pd.read_csv(f, low_memory=False, dtype={"STATEFP20": str, "COUNTYFP20": str, "TRACTCE20": str}) for f in files], ignore_index=True)
D["pop"] = D["pop"].fillna(0); print("cities", D.city.nunique(), "blocks", len(D), "residents", int(D["pop"].sum()))
F = ["tree", "shrub", "grass"]; R = {}
# ---------- USA Structures
occ, prim = {}, {}
for f in glob.glob(EXP + "out/household/*_occ.json"):
    j = json.load(open(f))
    for k, v in j["OCC_CLS"].items(): occ[k] = occ.get(k, 0) + v
    for k, v in j["PRIM_OCC_residential"].items(): prim[k] = prim.get(k, 0) + v
R["structures_total"] = int(sum(occ.values())); R["OCC_CLS"] = dict(sorted(occ.items(), key=lambda x: -x[1])); R["PRIM_OCC_residential"] = dict(sorted(prim.items(), key=lambda x: -x[1]))
P = D[D["pop"] > 0]
R["blocks_populated"] = len(P); R["pop_share_by_source"] = (P.groupby("hh_source")["pop"].sum() / P["pop"].sum()).round(4).to_dict(); R["block_share_by_source"] = P.hh_source.value_counts(normalize=True).round(4).to_dict()
R["residential_structures_in_blocks"] = int(D.n_res.sum()); R["median_res_per_populated_block"] = float(P.n_res.median())
print(json.dumps({k: R[k] for k in R}, indent=1)[:1800])
# ---------- agreement between definitions (populated blocks with a residential structure)
V = {"stored": "stored_", "uni": "uni_", "hh": "hh_", "hha": "hha_"}
Q = P[(P.n_res > 0)].dropna(subset=["uni_tree", "hh_tree", "stored_tree"])
agree = []
for c in F:
    for a, b in (("uni", "hh"), ("uni", "hha"), ("stored", "uni"), ("stored", "hh")):
        x, y = Q[V[a] + c], Q[V[b] + c]
        per = Q.groupby("city").apply(lambda d: stats.spearmanr(d[V[a] + c], d[V[b] + c])[0] if len(d) > 20 else np.nan)
        agree.append(dict(form=c, a=a, b=b, n=len(Q), pearson=x.corr(y), spearman_city_median=per.median(), spearman_city_q10=per.quantile(0.1),
                          mad_pp=np.average((x - y).abs(), weights=Q["pop"]) * 100, p95_abs_pp=float((x - y).abs().quantile(0.95)) * 100))
A = pd.DataFrame(agree); A.to_csv(OUT + "c12_agreement.csv", index=False); pd.set_option("display.width", 250); print(A.round(3).to_string(index=False))
print("within-block SD of household exposure (pp), pop-weighted mean:", {c: round(float(np.average(Q[f"hhsd_{c}"].fillna(0), weights=Q["pop"]) * 100), 3) for c in F}, "| union area km2 median", Q.uni_km2.median())
# ---------- grade means and D/A ratios under each definition (population-weighted; cities with A and D)
G = P[P.grade.isin(list("ABCD"))]
rows = []
for v, pre in V.items():
    for c in F + ["all"]:
        col = (G[[pre + f for f in F]].sum(axis=1, min_count=3) if c == "all" else G[pre + c])
        g = G.assign(val=col).dropna(subset=["val"])
        cm = g.groupby(["city", "grade"]).apply(lambda d: np.average(d.val, weights=d["pop"])).unstack()
        cm = cm.dropna(subset=["A", "D"])
        rows.append(dict(definition=v, form=c, cities=len(cm), A=cm.A.mean() * 100, B=cm.B.mean() * 100, C=cm.C.mean() * 100, D=cm.D.mean() * 100, ratio_DA=cm.D.mean() / cm.A.mean(), share_cities_A_gt_D=(cm.A > cm.D).mean()))
GM = pd.DataFrame(rows); GM.to_csv(OUT + "c12_grade_means.csv", index=False); print(GM.round(3).to_string(index=False))
json.dump(R, open(OUT + "c12_structures.json", "w"), indent=1)
