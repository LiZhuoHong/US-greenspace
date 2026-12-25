"""HOLC gradients of residential greenspace exposure under different buffers, kernels and edge treatments (Supplementary Note 2; Supplementary Table 7)."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import glob, json, warnings
import numpy as np, pandas as pd
from scipy.stats import kendalltau, spearmanr
warnings.filterwarnings("ignore")
EXP = config.WORK
KER = ["block", "r250", "r500", "r1000", "r2000", "gauss", "exp"]; CLS = ["tree", "shrub", "grass", "veg"]; G = list("ABCD"); GN = {g: i + 1 for i, g in enumerate(G)}
rng = np.random.default_rng(7)


def city_stats(d, col, gcol="grade_paper", mask=None):
    """population-weighted mean by grade and Kendall tau between grade and block exposure"""
    x = d if mask is None else d[mask]
    x = x[x[gcol].isin(G) & x[col].notna() & (x["pop"] > 0)]
    out = {}
    for g in G:
        s = x[x[gcol] == g]
        out[g] = np.average(s[col], weights=s["pop"]) if len(s) >= 5 else np.nan
    out["tau"] = kendalltau(x[gcol].map(GN), x[col]).statistic if x[gcol].nunique() >= 2 and len(x) >= 20 else np.nan
    out["n"] = len(x)
    return out


rows, agree, edge, paper = [], [], [], []
for f in sorted(glob.glob(EXP + "out/exposure/*.csv")):
    d = pd.read_csv(f, low_memory=False); city = d["city"].iloc[0]
    for k in KER:
        d[f"veg_{k}"] = d[f"tree_{k}"] + d[f"shrub_{k}"] + d[f"grass_{k}"]
    d["veg_r1000_trunc"] = d["tree_r1000_trunc"] + d["shrub_r1000_trunc"] + d["grass_r1000_trunc"]
    full = d["cov_r1000"] >= 0.99
    for c in CLS:
        for k in KER:
            rows.append(dict(city=city, cls=c, variant=k, **city_stats(d, f"{c}_{k}")))
        rows.append(dict(city=city, cls=c, variant="r1000_fullcov", **city_stats(d, f"{c}_r1000", mask=full)))          # blocks whose 1-km buffer is fully mapped
        rows.append(dict(city=city, cls=c, variant="r1000_trunc", **city_stats(d, f"{c}_r1000_trunc")))                 # unmapped part counted as no vegetation
        rows.append(dict(city=city, cls=c, variant="r1000_pointgrade", **city_stats(d, f"{c}_r1000", gcol="grade_point")))  # other rule for the block grade
        v = d[d["pop"] > 0]
        for k in KER:
            if k != "r1000" and v[f"{c}_{k}"].notna().sum() > 20:
                agree.append(dict(city=city, cls=c, variant=k, rho=spearmanr(v[f"{c}_{k}"], v[f"{c}_r1000"], nan_policy="omit").statistic))
        if f"paper_{c}" in d and d[f"paper_{c}"].notna().sum() > 20:
            paper.append(dict(city=city, cls=c, rho=spearmanr(d[f"paper_{c}"], d[f"{c}_r1000"], nan_policy="omit").statistic))
    v = d[d["pop"] > 0]
    edge.append(dict(city=city, blocks=len(v), pop=v["pop"].sum(), **{f"blocks_lt99_{k}": float((v[f"cov_{k}"] < 0.99).mean()) for k in KER[1:]},
                     **{f"pop_lt99_{k}": float(v.loc[v[f"cov_{k}"] < 0.99, "pop"].sum() / v["pop"].sum()) for k in KER[1:]},
                     **{f"meancov_{k}": float(np.average(v[f"cov_{k}"].fillna(0), weights=v["pop"])) for k in KER[1:]},
                     graded_blocks=int(v["grade_paper"].isin(G).sum()), same_grade=float((v["grade_paper"].fillna("-") == v["grade_point"].fillna("-")).mean())))
R = pd.DataFrame(rows); R.to_csv(EXP + "out/tables/exposure_city_grade.csv", index=False)
A = pd.DataFrame(agree); A.to_csv(EXP + "out/tables/exposure_rank_agreement_by_city.csv", index=False); E = pd.DataFrame(edge); E.to_csv(EXP + "out/tables/exposure_edge_by_city.csv", index=False); P = pd.DataFrame(paper)
summ = []
for (c, k), x in R.groupby(["cls", "variant"]):
    ad = x[["A", "D"]].dropna(); v = x[G].values; idx = rng.integers(0, len(v), (2000, len(v)))
    bs = np.nanmean(v[idx], axis=1); rel = bs[:, 3] / bs[:, 0]; tau = x["tau"].dropna()
    summ.append(dict(cls=c, variant=k, n_cities=len(x), **{f"mean_{g}": x[g].mean() for g in G}, **{f"lo_{g}": np.percentile(bs[:, i], 2.5) for i, g in enumerate(G)},
                     **{f"hi_{g}": np.percentile(bs[:, i], 97.5) for i, g in enumerate(G)}, d_over_a=x["D"].mean() / x["A"].mean(), d_over_a_lo=np.percentile(rel, 2.5), d_over_a_hi=np.percentile(rel, 97.5),
                     n_A_and_D=len(ad), share_A_gt_D=(ad.A > ad.D).mean(), n_tau=len(tau), n_tau_neg=int((tau < 0).sum()), share_tau_neg=(tau < 0).mean(), tau_median=tau.median(),
                     rho_vs_1km=A[(A.cls == c) & (A.variant == k)]["rho"].median() if k in KER else np.nan))
S = pd.DataFrame(summ); S.to_csv(EXP + "out/tables/exposure_sensitivity_summary.csv", index=False)
H = dict(n_cities=int(E.shape[0]), blocks=int(E.blocks.sum()), population=float(E["pop"].sum()),
         edge={k: dict(pop_share_lt99=float((E[f"pop_lt99_{k}"] * E["pop"]).sum() / E["pop"].sum()), block_share_lt99=float((E[f"blocks_lt99_{k}"] * E["blocks"]).sum() / E["blocks"].sum()),
                       mean_coverage=float((E[f"meancov_{k}"] * E["pop"]).sum() / E["pop"].sum()), city_median_pop_share_lt99=float(E[f"pop_lt99_{k}"].median())) for k in KER[1:]},
         same_grade_two_rules=float((E.same_grade * E.blocks).sum() / E.blocks.sum()),
         rho_with_paper_values={c: dict(median=float(P[P.cls == c].rho.median()), q25=float(P[P.cls == c].rho.quantile(.25)), q75=float(P[P.cls == c].rho.quantile(.75))) for c in ("tree", "shrub", "grass")})
json.dump(H, open(EXP + "out/tables/exposure_headline.json", "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(S[["cls", "variant", "mean_A", "mean_B", "mean_C", "mean_D", "d_over_a", "d_over_a_lo", "d_over_a_hi", "share_A_gt_D", "n_tau", "n_tau_neg", "tau_median", "rho_vs_1km"]].round(3).to_string())
print(json.dumps(H, indent=1))
