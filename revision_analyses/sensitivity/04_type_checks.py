"""Checks on vegetation type (Supplementary Notes 4 and 5).
(1) leaf phenology / leaf type against the GLC_FCS10 fine classes (the 10-m labels) -- area cross-tabulation;
(2) area of the eight classes, share of the mixed class;
(3) propagation of misclassification between types to the HOLC gradient (sweep of confusion rates)."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import glob, os, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
E15 = config.W15
E24 = config.W24
EXP = config.WORK
H = {}
# ---------- (1) GLC_FCS10 fine classes x our classes ----------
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

# ---------- (2) area of the eight classes ----------
cities = [l.strip() for l in open(os.path.join(_HERE, "cities.txt")) if l.strip()]; A = np.zeros(8); per = []
for c_ in cities:
    a = np.load(E15 + f"out/agg/{c_}.npz"); b = np.load(E15 + f"out/anc/{c_}.npz"); v = a["cls"][:, b["core"] == 1].sum(1) * 0.25e-6        # 3600 sub-pixels per 900 m2
    A += v; per.append(dict(city=c_, **{k: float(q) for k, q in zip(["EBT", "DBT", "ENT", "DNT", "mixed", "ES", "DS", "grass"], v)}))
PC = pd.DataFrame(per); PC.to_csv(EXP + "out/tables/class_area_by_city_km2.csv", index=False)
H["class_km2"] = {k: float(q) for k, q in zip(["EBT", "DBT", "ENT", "DNT", "mixed", "ES", "DS", "grass"], A)}; H["mixed_share_of_tree"] = float(A[4] / A[:5].sum()); H["mixed_share_of_veg"] = float(A[4] / A.sum())
ms = PC.mixed / PC[["EBT", "DBT", "ENT", "DNT", "mixed"]].sum(1); H["mixed_share_city"] = dict(median=float(ms.median()), q90=float(ms.quantile(.9)), max=float(ms.max()), n_gt10=int((ms > .1).sum()), n_lt1=int((ms < .01).sum()))

# ---------- (3) misclassification sweep ----------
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
pd.set_option("display.width", 250); print(T.round(1).to_string()); print(json.dumps(H, indent=1))
