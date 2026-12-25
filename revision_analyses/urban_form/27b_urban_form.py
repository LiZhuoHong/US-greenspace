"""HOLC grade, urban form, income and education (census blocks), and the cities of the Inc-/Edu- type (census tracts); Supplementary Note 6.
Inputs: out/household/<city>.csv (block table of ../household_exposure/16_household_exposure.py) and out/parks/<city>.csv (script 27a).  Outputs: out/tables/c22_*.csv, c35_*.csv, c22_headline.json"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import glob, json, os, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
EXP = config.WORK; OUT = EXP + "out/tables/"
KEY = ["STATEFP20", "COUNTYFP20", "TRACTCE20", "BLOCKCE20"]; DT = {k: str for k in KEY}
D = pd.concat([pd.read_csv(f, low_memory=False, dtype=DT) for f in sorted(glob.glob(EXP + "out/household/*__*.csv"))], ignore_index=True)
PK = pd.concat([pd.read_csv(f, dtype=DT).assign(city=os.path.basename(f)[:-4]) for f in sorted(glob.glob(EXP + "out/parks/*__*.csv"))], ignore_index=True).drop_duplicates(["city"] + KEY)
n0 = len(D); D = D.merge(PK[["city"] + KEY + ["park1k", "park_dist_m", "park_here"]], on=["city"] + KEY, how="left"); assert len(D) == n0
D["pop"] = D["pop"].fillna(0); P = D[D["pop"] > 0].copy(); H = {}
print("cities", D.city.nunique(), "blocks", len(D), "populated", len(P), "with park data", int(P.park1k.notna().sum()))
F = ["tree", "shrub", "grass"]

def fe_ols(y, X, city):
    """OLS with city fixed effects (within transformation) and standard errors clustered by city."""
    Z = pd.concat([y.rename("y"), X], axis=1); Zd = Z - Z.groupby(city).transform("mean"); yv, Xv = Zd["y"].values, Zd[X.columns].values
    b, *_ = np.linalg.lstsq(Xv, yv, rcond=None); e = yv - Xv @ b; XtXi = np.linalg.pinv(Xv.T @ Xv); meat = np.zeros((Xv.shape[1],) * 2)
    for _, idx in pd.Series(np.arange(len(yv))).groupby(city.values):
        s = Xv[idx.values].T @ e[idx.values]; meat += np.outer(s, s)
    ncl = city.nunique(); V = XtXi @ meat @ XtXi * ncl / (ncl - 1); return b, V, 1 - (e ** 2).sum() / (yv ** 2).sum()

# ------------------------------------------------------------------ sample: graded blocks
M = P[P.grade.isin(list("ABCD"))].dropna(subset=["blk_tree", "area_km2"]).copy(); M = M[M.area_km2 > 0]
M["ldens"] = np.log1p(M["pop"] / M.area_km2); M["bcov"] = np.clip(M.sqm_all / (M.area_km2 * 1e6), 0, 1); M["lbld"] = np.log1p(M.n_all / M.area_km2); M["nonres"] = np.where(M.n_all > 0, 1 - M.n_res / M.n_all.clip(lower=1), 0)
M["linc"] = np.log(M.income_s_1.where(M.income_s_1 > 0)); M = M.dropna(subset=["linc", "edu_score", "dist_centre_km"]); M = M[M.edu_score > 0].copy()
for g in "BCD": M["g" + g] = (M.grade == g).astype(float)
FORM = ["ldens", "bcov", "lbld", "nonres", "dist_centre_km"]
H["n_blocks"] = len(M); H["n_cities"] = int(M.city.nunique()); H["grade_n"] = M.grade.value_counts().to_dict(); print("graded blocks", len(M), "cities", M.city.nunique(), H["grade_n"])
H["covariate_means_by_grade"] = M.assign(dens=M["pop"] / M.area_km2, inc=M.income_s_1).groupby("grade")[["dens", "bcov", "nonres", "dist_centre_km", "inc", "edu_score", "blk_tree", "blk_shrub", "blk_grass", "uni_tree", "park1k"]].median().round(4).to_dict()
cm_ = M.assign(dens=M["pop"] / M.area_km2, inc=M.income_s_1, bcov_pct=M.bcov * 100, nonres_pct=M.nonres * 100, park_pct=M.park1k * 100).groupby(["city", "grade"])[["dens", "bcov_pct", "nonres_pct", "dist_centre_km", "inc", "edu_score", "park_pct"]].mean().unstack("grade")
cm_ = cm_[cm_[("dens", "A")].notna() & cm_[("dens", "D")].notna()]; H["covariates_city_mean_by_grade"] = {v: {g: float(cm_[(v, g)].mean()) for g in "ABCD"} for v in ("dens", "bcov_pct", "nonres_pct", "dist_centre_km", "inc", "edu_score", "park_pct")}; H["covariates_n_cities"] = int(len(cm_))
print("mean over", len(cm_), "cities of block means by grade:", json.dumps(H["covariates_city_mean_by_grade"], indent=0))
YS = [("tree cover", "blk_tree"), ("shrub cover", "blk_shrub"), ("grass cover", "blk_grass"), ("tree exposure", "uni_tree"), ("shrub exposure", "uni_shrub"), ("grass exposure", "uni_grass")]

# ------------------------------------------------------------------ (a1) grade differences with and without urban form (three steps)
specs = {"M0": [], "M1": FORM, "M2": FORM + ["linc", "edu_score"]}; reg = []
for nm, yc in YS:
    MM = M.dropna(subset=[yc])
    for sn, cov in specs.items():
        X = MM[["gB", "gC", "gD"] + cov]; b, V, r2 = fe_ols(MM[yc] * 100, X, MM.city); se = np.sqrt(np.diag(V))
        for i, t in enumerate(X.columns): reg.append(dict(outcome=nm, model=sn, term=t, coef=b[i], se=se[i], n=len(MM), cities=MM.city.nunique(), r2_within=r2))
RG = pd.DataFrame(reg); RG.to_csv(OUT + "c22_regression.csv", index=False)
print(RG[RG.term.isin(["gB", "gC", "gD"])].pivot_table(index=["outcome", "model"], columns="term", values=["coef", "se"]).round(2).to_string())
print(RG[(RG.outcome == "tree cover") & (RG.model == "M2")].round(3).to_string(index=False))

# ------------------------------------------------------------------ (a2) city by city: D-A difference in tree cover before and after the urban-form covariates
rows = []
for city, d in M.groupby("city"):
    if (d.grade == "A").sum() < 20 or (d.grade == "D").sum() < 20: continue
    for nm, yc in YS[:3]:
        for sn, cov in (("M0", []), ("M1", FORM)):
            X = np.column_stack([np.ones(len(d))] + [d[c].values for c in ["gB", "gC", "gD"] + cov]); y = d[yc].values * 100
            b, *_ = np.linalg.lstsq(X, y, rcond=None); rows.append(dict(city=city, outcome=nm, model=sn, dA=b[3], n=len(d)))
CB = pd.DataFrame(rows); CB.to_csv(OUT + "c22_city_DA.csv", index=False); w = CB.pivot_table(index=["city", "outcome"], columns="model", values="dA").reset_index()
H["city_DA"] = {o: dict(n_cities=int(len(x)), neg_M0=int((x.M0 < 0).sum()), neg_M1=int((x.M1 < 0).sum()), median_M0=float(x.M0.median()), median_M1=float(x.M1.median())) for o, x in w.groupby("outcome")}; print("city-by-city D-A:", json.dumps(H["city_DA"], indent=1))

# ------------------------------------------------------------------ (a3) matched cells: same city, same quintile of building coverage and of population density
M["q_bcov"] = M.groupby("city").bcov.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)); M["q_dens"] = M.groupby("city").ldens.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
def matched(g1, g2, yc, minn=5):
    d = M[M.grade.isin([g1, g2])]; a = d.groupby(["city", "q_bcov", "q_dens", "grade"])[yc].agg(["mean", "size"]).unstack("grade")
    a = a[(a[("size", g1)] >= minn) & (a[("size", g2)] >= minn)].copy(); a["diff"] = (a[("mean", g2)] - a[("mean", g1)]) * 100; a["w"] = np.minimum(a[("size", g1)], a[("size", g2)])
    cdiff = a.groupby(level="city").apply(lambda x: np.average(x["diff"], weights=x["w"])); cw = a.groupby(level="city")["w"].sum()
    rng = np.random.default_rng(1); v = cdiff.values; ww = cw.values; bs = [np.average(v[i], weights=ww[i]) for i in (rng.integers(0, len(v), len(v)) for _ in range(2000))]
    return dict(pair=f"{g2}-{g1}", outcome=yc, diff=float(np.average(v, weights=ww)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), cities=int(len(v)), cells=int(len(a)), blocks=int(a[("size", g1)].sum() + a[("size", g2)].sum()), share_cities_negative=float((v < 0).mean()))
def raw(g1, g2, yc):
    d = M[M.grade.isin([g1, g2])]; a = d.groupby(["city", "grade"])[yc].agg(["mean", "size"]).unstack("grade"); a = a[(a[("size", g1)] >= 5) & (a[("size", g2)] >= 5)]
    return float(np.average((a[("mean", g2)] - a[("mean", g1)]) * 100, weights=np.minimum(a[("size", g1)], a[("size", g2)])))
mt = []
for yc in ("blk_tree", "blk_shrub", "blk_grass", "uni_tree"):
    for g2 in "BCD":
        r = matched("A", g2, yc); r["raw_diff"] = raw("A", g2, yc); mt.append(r)
MT = pd.DataFrame(mt); MT.to_csv(OUT + "c22_matched.csv", index=False); print(MT.round(2).to_string(index=False))
ST = {}
for q in ("q_bcov", "q_dens"):
    for yc in ("blk_tree", "blk_shrub", "blk_grass"):
        cm = M.groupby(["city", q, "grade"])[yc].mean().unstack(); st = cm.groupby(level=1).mean() * 100; st["n_cities_AD"] = cm.dropna(subset=["A", "D"]).groupby(level=1).size(); st["D_minus_A_same_cities"] = (cm.dropna(subset=["A", "D"]).assign(d=lambda x: x.D - x.A).groupby(level=1).d.mean() * 100)
        st.to_csv(OUT + f"c22_strata_{q}_{yc}.csv"); ST[f"{q}_{yc}"] = st.round(2)
print(ST["q_bcov_blk_tree"].to_string()); print(ST["q_dens_blk_tree"].to_string())

# ------------------------------------------------------------------ (b1) income and education slopes within each grade, with and without urban form
M["linc_c"] = M.linc - M.groupby("city").linc.transform("mean"); M["edu_c"] = M.edu_score - M.groupby("city").edu_score.transform("mean")
for g in "ABCD":
    M["inc_" + g] = M.linc_c * (M.grade == g); M["edu_" + g] = M.edu_c * (M.grade == g)
SL = []; IT = [f"inc_{g}" for g in "ABCD"] + [f"edu_{g}" for g in "ABCD"]
for nm, yc in YS:
    MM = M.dropna(subset=[yc])
    for sn, cov in (("without urban form", []), ("with urban form", FORM)):
        X = MM[["gB", "gC", "gD"] + IT + cov]; b, V, r2 = fe_ols(MM[yc] * 100, X, MM.city); cols = list(X.columns)
        for t in IT:
            i = cols.index(t); k = np.log(2) if t.startswith("inc") else 1.0; SL.append(dict(outcome=nm, model=sn, var=t[:3], grade=t[-1], slope=b[i] * k, se=np.sqrt(V[i, i]) * k, n=len(MM), r2_within=r2))
        for v in ("inc", "edu"):                                  # Wald test: slope in grade D equal to slope in grade A
            i, j = cols.index(v + "_D"), cols.index(v + "_A"); dd = b[i] - b[j]; sd = np.sqrt(V[i, i] + V[j, j] - 2 * V[i, j]); k = np.log(2) if v == "inc" else 1.0
            SL.append(dict(outcome=nm, model=sn, var=v, grade="D-A", slope=dd * k, se=sd * k, n=len(MM), r2_within=r2))
        for t in ("gB", "gC", "gD"): i = cols.index(t); SL.append(dict(outcome=nm, model=sn, var="grade", grade=t[-1], slope=b[i], se=np.sqrt(V[i, i]), n=len(MM), r2_within=r2))
SL = pd.DataFrame(SL); SL["z"] = SL.slope / SL.se; SL["p"] = 2 * stats.norm.sf(SL.z.abs()); SL.to_csv(OUT + "c22_slopes.csv", index=False)
print(SL[SL["var"] != "grade"].pivot_table(index=["outcome", "var", "grade"], columns="model", values=["slope", "se"]).round(2).to_string())
# pooled income and education slopes (no interaction): do they change when urban form is added?
PS = []
for nm, yc in YS:
    MM = M.dropna(subset=[yc])
    for sn, cov in (("without urban form", []), ("with urban form", FORM)):
        X = MM[["gB", "gC", "gD", "linc_c", "edu_c"] + cov]; b, V, r2 = fe_ols(MM[yc] * 100, X, MM.city)
        PS += [dict(outcome=nm, model=sn, var="inc", slope=b[3] * np.log(2), se=np.sqrt(V[3, 3]) * np.log(2)), dict(outcome=nm, model=sn, var="edu", slope=b[4], se=np.sqrt(V[4, 4]))]
PS = pd.DataFrame(PS); PS.to_csv(OUT + "c22_pooled_slopes.csv", index=False); print(PS.pivot_table(index=["outcome", "var"], columns="model", values=["slope", "se"]).round(2).to_string())

# ------------------------------------------------------------------ (b2) grade differences within city-specific terciles of income and of education
for v, src in (("ti", "linc"), ("te", "edu_score")): M[v] = M.groupby("city")[src].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
TC = []
for v, lab in (("ti", "income"), ("te", "education")):
    for nm, yc in YS[:4]:
        cm = M.groupby(["city", v, "grade"])[yc].agg(["mean", "size"]); ok = cm["size"] >= 5; cm = cm["mean"].where(ok).unstack("grade")
        mean = cm.groupby(level=1).mean() * 100; both = cm.dropna(subset=["A", "D"])
        for t in range(3):
            x = both.xs(t, level=1); d = (x.D - x.A) * 100; r = dict(by=lab, tercile=t, outcome=nm, **{g: float(mean.loc[t, g]) for g in "ABCD"}, n_cities_AD=int(len(x)), D_minus_A=float(d.mean()), share_cities_D_lower=float((d < 0).mean()))
            MMt = M[M[v] == t].dropna(subset=[yc])                 # model-based difference inside the tercile, with urban form
            for sn, cov in (("adj_none", []), ("adj_form", FORM)):
                X = MMt[["gB", "gC", "gD"] + cov]; b, V, _ = fe_ols(MMt[yc] * 100, X, MMt.city); r[sn + "_D"] = float(b[2]); r[sn + "_D_se"] = float(np.sqrt(V[2, 2]))
            TC.append(r)
TC = pd.DataFrame(TC); TC.to_csv(OUT + "c22_terciles.csv", index=False); print(TC.round(2).to_string(index=False))

# ------------------------------------------------------------------ tracts, all populated blocks of a city
P["tkey"] = P.STATEFP20 + "_" + P.COUNTYFP20 + "_" + P.TRACTCE20; P["tot"] = P.stored_tree + P.stored_shrub + P.stored_grass
def wavg(d, c):
    m = d[c].notna() & (d["pop"] > 0); return np.average(d.loc[m, c], weights=d.loc[m, "pop"]) if m.any() else np.nan
def tract(d):
    o = {"pop": d["pop"].sum(), "area_km2": d.area_km2.sum(), "bld_sqm": d.sqm_all.sum(), "n_bld": d.n_all.sum(), "n_res": d.n_res.sum(), "graded_share": d.loc[d.grade.isin(list("ABCD")), "pop"].sum() / d["pop"].sum()}
    for c in ("tot", "stored_tree", "stored_shrub", "stored_grass", "blk_tree", "blk_shrub", "blk_grass", "income_s_1", "edu_score", "park1k", "park_dist_m", "dist_centre_km"): o[c] = wavg(d, c)
    return pd.Series(o)
TR = P.groupby(["city", "tkey"]).apply(tract).reset_index(); TR = TR[(TR.income_s_1 > 0) & (TR.edu_score > 0) & TR.tot.notna() & (TR.area_km2 > 0)].copy()
TR["dens"] = TR["pop"] / TR.area_km2; TR["ldens"] = np.log(TR.dens); TR["bcov"] = np.clip(TR.bld_sqm / (TR.area_km2 * 1e6), 0, 1); TR["linc"] = np.log(TR.income_s_1)
TR["edu_n"] = (TR.edu_score - TR.edu_score.min()) / (TR.edu_score.max() - TR.edu_score.min()); TR["inc_n"] = (TR.income_s_1 - TR.income_s_1.min()) / (TR.income_s_1.max() - TR.income_s_1.min())
TR.to_csv(OUT + "c35_tracts.csv", index=False); print("tracts", len(TR), "cities", TR.city.nunique())
def sp(a, b):
    m = a.notna() & b.notna(); return stats.spearmanr(a[m], b[m])[0] if m.sum() >= 8 else np.nan
def std(s): return (s - s.mean()) / s.std()
cv = []
for city, d in TR.groupby("city"):
    if len(d) < 10: continue
    r = dict(city=city, n=len(d))
    for c in ("tot", "stored_tree"):                              # disparity vector as in Fig. 4: top 20% minus bottom 20% of exposure
        lo, hi = d[c] <= np.percentile(d[c], 20), d[c] >= np.percentile(d[c], 80); dx, dy = d.edu_n[hi].mean() - d.edu_n[lo].mean(), d.inc_n[hi].mean() - d.inc_n[lo].mean()
        r[c + "_dx"], r[c + "_dy"], r[c + "_angle"], r[c + "_len"] = dx, dy, np.degrees(np.arctan2(dy, dx)), np.hypot(dx, dy)
        for k in ("park1k", "dens", "bcov", "dist_centre_km", "income_s_1", "edu_score", "park_dist_m"): r[f"{c}_hi_{k}"], r[f"{c}_lo_{k}"] = d.loc[hi, k].mean(), d.loc[lo, k].mean()
    for a, b in (("tot", "linc"), ("tot", "edu_score"), ("tot", "ldens"), ("tot", "bcov"), ("tot", "park1k"), ("tot", "dist_centre_km"), ("linc", "ldens"), ("linc", "bcov"), ("linc", "park1k"), ("linc", "dist_centre_km"), ("edu_score", "ldens"), ("stored_tree", "linc"), ("stored_tree", "ldens"), ("stored_tree", "park1k")):
        r[f"r_{a}_{b}"] = sp(d[a], d[b])
    # standardised regression of exposure on income and education, then with density, building coverage, park share and distance to the centre
    z = d.dropna(subset=["park1k", "dist_centre_km"])
    if len(z) >= 15:
        y = std(z.tot).values
        for sn, cov in (("s0", ["linc", "edu_score"]), ("s1", ["linc", "edu_score", "ldens", "bcov"]), ("s2", ["linc", "edu_score", "ldens", "bcov", "park1k", "dist_centre_km"]), ("s3", ["linc", "ldens", "bcov", "park1k", "dist_centre_km"]), ("s4", ["linc"])):
            X = np.column_stack([np.ones(len(z))] + [std(z[c]).values for c in cov]); b, res_, *_ = np.linalg.lstsq(X, y, rcond=None); e = y - X @ b
            se = np.sqrt(np.diag(np.linalg.pinv(X.T @ X)) * (e @ e) / max(len(z) - X.shape[1], 1)); r[sn + "_inc"], r[sn + "_inc_se"], r[sn + "_r2"] = b[1], se[1], 1 - (e @ e) / (y @ y)
            if "edu_score" in cov: r[sn + "_edu"], r[sn + "_edu_se"] = b[2], se[2]
            if sn == "s2":
                for i, c in enumerate(cov): r["s2_b_" + c] = b[i + 1]
    cv.append(r)
CV = pd.DataFrame(cv); a = CV.tot_angle; CV["pattern"] = np.where((a >= 0) & (a <= 90), "Inc+/Edu+", np.where(a > 90, "Inc+/Edu-", np.where(a < -90, "Inc-/Edu-", "Inc-/Edu+")))
U = pd.read_csv(config.VECTOR_TABLE); ua = U.GE_all_tot_angle_deg                  # disparity vectors of Fig. 4
U["pattern_paper"] = np.where((ua >= 0) & (ua <= 90), "Inc+/Edu+", np.where(ua > 90, "Inc+/Edu-", np.where(ua < -90, "Inc-/Edu-", "Inc-/Edu+")))
CV = CV.merge(U[["city", "pattern_paper"]], on="city", how="left")
CV.to_csv(OUT + "c35_city.csv", index=False)
pc = "pattern_paper" if "pattern_paper" in CV else "pattern"
show = ["city", "n", "tot_angle", "tot_len", "r_tot_linc", "r_tot_ldens", "r_tot_park1k", "r_linc_ldens", "r_linc_park1k", "r_linc_dist_centre_km", "s0_inc", "s1_inc", "s2_inc", "s0_edu", "s2_edu", "s0_r2", "s2_r2"]
print(CV[CV[pc] == "Inc-/Edu-"].sort_values("tot_len", ascending=False)[show].round(2).to_string(index=False))
grp = CV.groupby(pc)[["r_tot_linc", "r_tot_ldens", "r_tot_bcov", "r_tot_park1k", "r_linc_ldens", "r_linc_bcov", "r_linc_park1k", "r_linc_dist_centre_km", "s0_inc", "s1_inc", "s2_inc", "s0_edu", "s2_edu"]].median().round(3); grp["n"] = CV.groupby(pc).size(); print(grp.to_string()); grp.to_csv(OUT + "c35_pattern_medians.csv")
H["c35_all_cities"] = dict(n=int(len(CV)), r_dy_vs_r_inc_dens=float(sp(CV.tot_dy, CV.r_linc_ldens)), r_dy_vs_r_inc_park=float(sp(CV.tot_dy, CV.r_linc_park1k)), r_dy_vs_r_inc_dist=float(sp(CV.tot_dy, CV.r_linc_dist_centre_km)), r_s0inc_vs_r_inc_dens=float(sp(CV.s0_inc, CV.r_linc_ldens)),
                           share_tot_dens_negative=float((CV.r_tot_ldens < 0).mean()), median_r_tot_dens=float(CV.r_tot_ldens.median()), median_r_tot_park=float(CV.r_tot_park1k.median()))
print(json.dumps(H["c35_all_cities"], indent=1))
m = TR[TR.city == "Manhattan__NY"]
if len(m):
    m = m.assign(q=pd.qcut(m.tot.rank(method="first"), 5, labels=False)); t = m.groupby("q").agg(n=("tot", "size"), exposure=("tot", "mean"), tree=("stored_tree", "mean"), income=("income_s_1", "median"), edu=("edu_score", "median"), dens=("dens", "median"), bcov=("bcov", "median"), park1k=("park1k", "mean"), park_dist=("park_dist_m", "median"), dist_centre=("dist_centre_km", "median")); print(t.round(3).to_string()); t.to_csv(OUT + "c35_manhattan_quintiles.csv")
# pooled over the cities of each pattern: exposure standardised within city, regressed on standardised income and education, then with density, building coverage, park share and distance to the centre (HC1 standard errors)
Z = TR.merge(CV[["city", pc]], on="city").dropna(subset=["park1k", "dist_centre_km", "ldens", "bcov"]).copy()
for c in ("tot", "stored_tree", "linc", "edu_score", "ldens", "bcov", "park1k", "dist_centre_km"): Z["z_" + c] = Z.groupby("city")[c].transform(lambda v: (v - v.mean()) / v.std() if v.std() > 0 else 0.0)
def hc(y, X):
    b, *_ = np.linalg.lstsq(X, y, rcond=None); e = y - X @ b; XtXi = np.linalg.pinv(X.T @ X); V = XtXi @ (X.T * e ** 2) @ X @ XtXi * len(y) / (len(y) - X.shape[1]); return b, np.sqrt(np.diag(V)), 1 - (e @ e) / (y @ y)
PL = []
for pat, d in Z.groupby(pc):
    for yv in ("tot", "stored_tree"):
        for sn, cov in (("income, education", ["linc", "edu_score"]), ("+ density, building coverage", ["linc", "edu_score", "ldens", "bcov"]), ("+ park share, distance to centre", ["linc", "edu_score", "ldens", "bcov", "park1k", "dist_centre_km"])):
            X = d[["z_" + c for c in cov]].values; b, se, r2 = hc(d["z_" + yv].values, X)
            for i, c in enumerate(cov): PL.append(dict(pattern=pat, outcome=yv, model=sn, term=c, coef=b[i], se=se[i], n=len(d), cities=d.city.nunique(), r2=r2))
PL = pd.DataFrame(PL); PL.to_csv(OUT + "c35_pooled.csv", index=False)
print(PL[PL.outcome == "tot"].pivot_table(index=["pattern", "model"], columns="term", values="coef").round(3).to_string()); print(PL[(PL.outcome == "tot") & (PL.term == "linc")].round(3).to_string(index=False))
big = CV[(CV[pc] == "Inc-/Edu-")].sort_values("n", ascending=False); print(big[["city", "n", "s4_inc", "s0_inc", "s0_inc_se", "s1_inc", "s1_inc_se", "s2_inc", "s2_inc_se", "s0_edu", "s2_edu", "s2_b_ldens", "s2_b_bcov", "s2_b_park1k", "s2_b_dist_centre_km", "s0_r2", "s2_r2", "r_tot_park1k", "r_linc_park1k", "r_tot_bcov", "r_linc_bcov"]].round(2).to_string(index=False))
hl = ["park1k", "dens", "bcov", "dist_centre_km", "income_s_1", "edu_score", "park_dist_m"]
print(big[["city"] + [f"tot_hi_{k}" for k in hl] + [f"tot_lo_{k}" for k in hl]].round(3).to_string(index=False))
json.dump(H, open(OUT + "c22_headline.json", "w"), indent=1, default=float)
