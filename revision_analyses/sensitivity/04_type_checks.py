"""Checks on vegetation type (Supplementary Notes 4 and 5).
(1) HOLC gradient and map error by grade against the 1-m EPA EnviroAtlas land cover (44 cities);
(2) leaf phenology / leaf type against the GLC_FCS10 fine classes (the 10-m labels) -- area cross-tabulation;
(3) area of the eight classes, share of the mixed class;
(4) propagation of misclassification between types to the HOLC gradient (sweep of confusion rates)."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import glob, os, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
E15 = config.W15
E24 = config.W24
EXP = config.WORK
H = {}; rng = np.random.default_rng(11)
MUL = {"non": [10, 20, 30], "tree": [40, 82, 91], "shrub": [52], "grass": [70, 92], "ag": [80]}


def grad(w):
    ad = w[["A", "D"]].dropna(); v = w[list("ABCD")].values; idx = rng.integers(0, len(v), (2000, len(v))); bs = np.nanmean(v[idx], axis=1); rel = bs[:, 3] / bs[:, 0]
    return dict(n_cities=int(len(w)), n_A_and_D=int(len(ad)), **{f"mean_{g}": float(w[g].mean()) for g in "ABCD"}, d_over_a=float(w["D"].mean() / w["A"].mean()),
                d_over_a_lo=float(np.percentile(rel, 2.5)), d_over_a_hi=float(np.percentile(rel, 97.5)), share_A_gt_D=float((ad.A > ad.D).mean()))


# ---------- (1) EnviroAtlas by HOLC grade ----------
rows = []; conf8 = np.zeros((9, 5))
for f in sorted(glob.glob(E15 + "out/mulc/*.npz")):
    z = np.load(f); base = os.path.basename(f)[:-4]; comm = base.split("__")[-1]; city = base[:-(len(comm) + 2)]
    a = np.load(E15 + f"out/anc/{city}.npz"); nv = z["nvalid"].astype(float); ok = (nv >= 890) & (a["core"] > 0)
    if ok.sum() < 500: continue
    codes = list(z["mulc_codes"]); mc = {k: sum(z["mulc_counts"][codes.index(c)].astype(float) for c in v) for k, v in MUL.items()}
    oc = {"tree": z["our_counts"][:5].astype(float).sum(0), "shrub": z["our_counts"][5:7].astype(float).sum(0), "grass": z["our_counts"][7].astype(float)}
    cf = z["conf"].astype(float)[:, 1:]; conf8 += np.array([[cf[i, [codes.index(c) for c in MUL[k]]].sum() for k in ("non", "tree", "shrub", "grass", "ag")] for i in range(9)])
    for gi, gn in enumerate("ABCD", 1):
        m = ok & (a["grade"] == gi)
        if m.sum() < 20: continue
        r = dict(city=city, community=comm, grade=gn, n_px=int(m.sum()))
        for src, cc in (("ours", oc), ("ea", mc)):
            for k in ("tree", "shrub", "grass"): r[f"{src}_{k}"] = float(100 * cc[k][m].sum() / nv[m].sum())
            r[f"{src}_woody"] = r[f"{src}_tree"] + r[f"{src}_shrub"]; r[f"{src}_low"] = r[f"{src}_shrub"] + r[f"{src}_grass"]; r[f"{src}_veg"] = r[f"{src}_tree"] + r[f"{src}_shrub"] + r[f"{src}_grass"]
        rows.append(r)
EA = pd.DataFrame(rows).groupby(["city", "grade"], as_index=False).apply(lambda x: pd.Series({c: np.average(x[c], weights=x.n_px) for c in x.columns if c.startswith(("ours_", "ea_"))} | {"n_px": x.n_px.sum()})).reset_index(drop=True)
EA.to_csv(EXP + "out/tables/enviroatlas_city_grade.csv", index=False)
S = []
for k in ("tree", "woody", "shrub", "grass", "low", "veg"):
    for src in ("ours", "ea"):
        S.append(dict(cls=k, source=src, **grad(EA.pivot(index="city", columns="grade", values=f"{src}_{k}").reindex(columns=list("ABCD")))))
    d = EA.assign(diff=EA[f"ours_{k}"] - EA[f"ea_{k}"]).pivot(index="city", columns="grade", values="diff").reindex(columns=list("ABCD"))
    S.append(dict(cls=k, source="ours minus ea", n_cities=len(d), **{f"mean_{g}": float(d[g].mean()) for g in "ABCD"}))
    wo = EA.pivot(index="city", columns="grade", values=f"ours_{k}"); we = EA.pivot(index="city", columns="grade", values=f"ea_{k}"); dd = pd.concat([(wo.A - wo.D).rename("o"), (we.A - we.D).rename("e")], axis=1).dropna()
    H[f"ea_r_AminusD_{k}"] = float(np.corrcoef(dd.o, dd.e)[0, 1]); H[f"ea_n_AminusD_{k}"] = int(len(dd)); H[f"ea_same_sign_{k}"] = float((np.sign(dd.o) == np.sign(dd.e)).mean())
S = pd.DataFrame(S); S.to_csv(EXP + "out/tables/enviroatlas_holc.csv", index=False)
c = conf8[:, :4]; c4 = np.array([c[0], c[1:6].sum(0), c[6:8].sum(0), c[8]]); c3 = np.array([[c4[0, 0], c4[0, 1:3].sum(), c4[0, 3]], [c4[1:3, 0].sum(), c4[1:3, 1:3].sum(), c4[1:3, 3].sum()], [c4[3, 0], c4[3, 1:3].sum(), c4[3, 3]]])
H["ea_conf4_km2"] = (c4 / 1e6).tolist(); H["ea_conf_our8_by_ea4_km2"] = (c / 1e6).tolist()
H["ea_overall4"] = float(np.trace(c4) / c4.sum()); H["ea_overall3_woody"] = float(np.trace(c3) / c3.sum()); H["ea_vegnonveg"] = float((c4[0, 0] + c4[1:, 1:].sum()) / c4.sum())
H["ea_users"] = dict(tree=float(c4[1, 1] / c4[1].sum()), woody=float(c3[1, 1] / c3[1].sum()), grass=float(c4[3, 3] / c4[3].sum()), veg=float(c4[1:, 1:].sum() / c4[1:].sum()), tree_as_any_veg=float(c4[1, 1:].sum() / c4[1].sum()))
H["ea_producers"] = dict(tree=float(c4[1, 1] / c4[:, 1].sum()), woody=float(c3[1, 1] / c3[:, 1].sum()), grass=float(c4[3, 3] / c4[:, 3].sum()), veg=float(c4[1:, 1:].sum() / c4[:, 1:].sum()))
H["ea_our_shrub_is"] = {k: float(v) for k, v in zip(("non", "tree", "shrub", "grass"), c4[2] / c4[2].sum())}; H["ea_our_tree_is"] = {k: float(v) for k, v in zip(("non", "tree", "shrub", "grass"), c4[1] / c4[1].sum())}

# ---------- (2) GLC_FCS10 fine classes x our classes ----------
P = np.load(E24 + "out/pooled.npz"); x = P["xt_glc"].astype(float) / 1e6          # km2, GLC code x our class [non, EBT, DBT, ENT, DNT, mixed, ES, DS, grass]
G = {"EBF": [51, 52], "DBF": [61, 62], "ENF": [71, 72], "DNF": [81, 82], "MF": [91, 92], "shrub_evg": [121], "shrub_dec": [122], "shrub_other": [120], "grass": [130]}
T = pd.DataFrame({k: x[v].sum(0) for k, v in G.items()}, index=["non", "EBT", "DBT", "ENT", "DNT", "mixed", "ES", "DS", "grass"]).T
T.to_csv(EXP + "out/tables/glc_type_by_our_class_km2.csv")
tt = T.loc[["EBF", "DBF", "ENF", "DNF", "MF"], ["EBT", "DBT", "ENT", "DNT", "mixed"]]
phen = np.array([[tt.loc[["EBF", "ENF"], ["EBT", "ENT"]].values.sum(), tt.loc[["EBF", "ENF"], ["DBT", "DNT"]].values.sum(), tt.loc[["EBF", "ENF"], "mixed"].sum()],
                 [tt.loc[["DBF", "DNF"], ["EBT", "ENT"]].values.sum(), tt.loc[["DBF", "DNF"], ["DBT", "DNT"]].values.sum(), tt.loc[["DBF", "DNF"], "mixed"].sum()],
                 [tt.loc["MF", ["EBT", "ENT"]].sum(), tt.loc["MF", ["DBT", "DNT"]].sum(), tt.loc["MF", "mixed"]]])            # GLC evergreen / deciduous / mixed  x  ours evergreen / deciduous / mixed
leaf = np.array([[tt.loc[["EBF", "DBF"], ["EBT", "DBT"]].values.sum(), tt.loc[["EBF", "DBF"], ["ENT", "DNT"]].values.sum()], [tt.loc[["ENF", "DNF"], ["EBT", "DBT"]].values.sum(), tt.loc[["ENF", "DNF"], ["ENT", "DNT"]].values.sum()]])
H["glc_tree_tree_km2"] = float(tt.values.sum()); H["glc_phen_km2"] = phen.tolist(); H["glc_leaf_km2"] = leaf.tolist()
H["glc_phen_agree_excl_mixed"] = float((phen[0, 0] + phen[1, 1]) / phen[:2, :2].sum()); H["glc_leaf_agree"] = float(np.trace(leaf) / leaf.sum())
H["glc_phen_recall"] = dict(evergreen=float(phen[0, 0] / phen[0].sum()), deciduous=float(phen[1, 1] / phen[1].sum()), mixed=float(phen[2, 2] / phen[2].sum()))
H["glc_fine5_agree"] = float(np.trace(tt.values) / tt.values.sum()); H["glc_fine5_matrix_km2"] = tt.round(2).values.tolist()
H["glc_class_area_km2"] = {k: float(T.loc[k].sum()) for k in T.index}; H["glc_mixed_share_of_glc_tree"] = float(T.loc["MF"].sum() / T.loc[["EBF", "DBF", "ENF", "DNF", "MF"]].values.sum())
H["our_mixed_is_glc"] = {k: float(tt.loc[k, "mixed"] / tt["mixed"].sum()) for k in tt.index}

# ---------- (3) area of the eight classes ----------
cities = [l.strip() for l in open(os.path.join(_HERE, "cities.txt")) if l.strip()]; A = np.zeros(8); per = []
for c_ in cities:
    a = np.load(E15 + f"out/agg/{c_}.npz"); b = np.load(E15 + f"out/anc/{c_}.npz"); v = a["cls"][:, b["core"] == 1].sum(1) * 0.25e-6        # 3600 sub-pixels per 900 m2
    A += v; per.append(dict(city=c_, **{k: float(q) for k, q in zip(["EBT", "DBT", "ENT", "DNT", "mixed", "ES", "DS", "grass"], v)}))
PC = pd.DataFrame(per); PC.to_csv(EXP + "out/tables/class_area_by_city_km2.csv", index=False)
H["class_km2"] = {k: float(q) for k, q in zip(["EBT", "DBT", "ENT", "DNT", "mixed", "ES", "DS", "grass"], A)}; H["mixed_share_of_tree"] = float(A[4] / A[:5].sum()); H["mixed_share_of_veg"] = float(A[4] / A.sum())
ms = PC.mixed / PC[["EBT", "DBT", "ENT", "DNT", "mixed"]].sum(1); H["mixed_share_city"] = dict(median=float(ms.median()), q90=float(ms.quantile(.9)), max=float(ms.max()), n_gt10=int((ms > .1).sum()), n_lt1=int((ms < .01).sum()))

# ---------- (4) misclassification sweep ----------
Gd = pd.read_csv(EXP + "out/tables/dates_city_grade.csv"); W = {k: Gd.pivot(index="city", columns="grade", values=k).reindex(columns=list("ABCD")) for k in ("tree", "shrub", "grass")}
sw = []
for p in np.arange(0, 0.51, 0.05):              # share of mapped tree that is in fact shrub
    for q in np.arange(0, 0.51, 0.05):          # share of mapped shrub that is in fact tree
        t = (1 - p) * W["tree"] + q * W["shrub"]; s = (1 - q) * W["shrub"] + p * W["tree"]; ad_t = t[["A", "D"]].dropna(); ad_s = s[["A", "D"]].dropna()
        sw.append(dict(pair="tree-shrub", p=round(p, 2), q=round(q, 2), tree_d_over_a=float(t.D.mean() / t.A.mean()), shrub_d_over_a=float(s.D.mean() / s.A.mean()), tree_A_gt_D=float((ad_t.A > ad_t.D).mean()), shrub_A_gt_D=float((ad_s.A > ad_s.D).mean()),
                       tree_A=float(t.A.mean()), tree_D=float(t.D.mean()), shrub_A=float(s.A.mean()), shrub_D=float(s.D.mean())))
        s2 = (1 - p) * W["shrub"] + q * W["grass"]; g2 = (1 - q) * W["grass"] + p * W["shrub"]; a1 = s2[["A", "D"]].dropna(); a2 = g2[["A", "D"]].dropna()
        sw.append(dict(pair="shrub-grass", p=round(p, 2), q=round(q, 2), tree_d_over_a=np.nan, shrub_d_over_a=float(s2.D.mean() / s2.A.mean()), grass_d_over_a=float(g2.D.mean() / g2.A.mean()), shrub_A_gt_D=float((a1.A > a1.D).mean()), grass_A_gt_D=float((a2.A > a2.D).mean())))
SW = pd.DataFrame(sw); SW.to_csv(EXP + "out/tables/misclassification_sweep.csv", index=False)
ts = SW[SW.pair == "tree-shrub"]; H["sweep_tree_d_over_a_range"] = [float(ts.tree_d_over_a.min()), float(ts.tree_d_over_a.max())]; H["sweep_shrub_d_over_a_range"] = [float(ts.shrub_d_over_a.min()), float(ts.shrub_d_over_a.max())]
H["sweep_tree_A_gt_D_min"] = float(ts.tree_A_gt_D.min()); H["sweep_shrub_A_gt_D_min"] = float(ts.shrub_A_gt_D.min())
sg = SW[SW.pair == "shrub-grass"]; H["sweep_sg_shrub_range"] = [float(sg.shrub_d_over_a.min()), float(sg.shrub_d_over_a.max())]; H["sweep_sg_grass_range"] = [float(sg.grass_d_over_a.min()), float(sg.grass_d_over_a.max())]
json.dump(H, open(EXP + "out/tables/type_headline.json", "w"), indent=1)
pd.set_option("display.width", 250); print(S.round(3).to_string()); print(T.round(1).to_string()); print(json.dumps(H, indent=1))
