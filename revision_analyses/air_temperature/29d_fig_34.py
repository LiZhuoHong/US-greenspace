"""Supplementary Fig. 10: predicted air temperature and vegetation temperature effect by HOLC grade in 21 cities."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
from nature_style import *
EXP = config.WORK
C = pd.read_csv(EXP + "out/tables/c34_city_ci.csv")
ST = {"asheville": "NC", "atlanta": "GA", "brockton": "MA", "brooklyn": "NY", "cedar_rapids": "IA", "charlotte": "NC", "columbus": "OH", "durham": "NC",
      "jacksonville": "FL", "knoxville": "TN", "little_rock": "AR", "lynchburg": "VA", "manhattan": "NY", "nashville": "TN", "oklahoma_city": "OK",
      "omaha": "NE", "philadelphia": "PA", "san_diego": "CA", "san_francisco": "CA", "spokane": "WA", "toledo": "OH"}
SUB = set()
C["name"] = C.city.str.replace("_", " ").str.title() + ", " + C.city.map(ST)
C["key"] = C.dT.fillna(-9); C = C.sort_values("key").reset_index(drop=True); y = np.arange(len(C))
fig = plt.figure(figsize=(W2, 112 * MM))
def AX(x, yy, w, h): return fig.add_axes([x / 183, yy / 112, w / 183, h / 112])
H = 88; Y0 = 14
a1 = AX(30, Y0, 44, H); a2 = AX(77, Y0, 26, H); a3 = AX(106, Y0, 30, H); a4 = AX(155, Y0 + 50, 26, 38); a5 = AX(155, Y0, 26, 38)
def rows(a):
    a.set(yticks=y, ylim=(-0.7, len(C) - 0.3)); a.grid(axis="y", color="#eeeeee", lw=0.4); a.set_axisbelow(True); a.axvline(0, color=INK2, lw=0.5)
for a, pre in ((a1, "T_"), (a3, "cool_")):
    rows(a)
    for i, r in C.iterrows():
        v = np.array([r[pre + g] for g in "ABCD"], float); ref = np.nanmean(v) if pre == "T_" else 0
        a.plot([np.nanmin(v - ref), np.nanmax(v - ref)], [i, i], color="#bdbdbd", lw=0.8, zorder=1)
        for g, x in zip("ABCD", v - ref):
            if np.isfinite(x): a.scatter(x, i, s=17, color=GRADE[g], edgecolor=INK2, linewidth=0.35, zorder=3)
a1.set_yticklabels(C.name); a1.set_xlabel("Predicted air temperature,\ndeviation from the mean of grades (°C)")
for t, c in zip(a1.get_yticklabels(), C.city): t.set_fontweight("bold" if c in SUB else "normal")
a3.set_yticklabels([]); a3.set_xlabel("Temperature effect of\nvegetation (°C)")
rows(a2); a2.set_yticklabels([])
for i, r in C.iterrows():
    if np.isfinite(r.dT):
        a2.plot([r.dT_lo, r.dT_hi], [i, i], color=INK2, lw=0.7, zorder=2)
        a2.scatter(r.dT, i, s=17, color=GRADE["D"] if r.dT > 0 else GRADE["B"], edgecolor=INK2, linewidth=0.35, zorder=3)
    else: a2.text(0.08, i, "no grade A", va="center", fontsize=5, color="#777777")
a2.set_xlabel("Grade D − grade A,\nair temperature (°C)")
a1.legend(handles=[Line2D([], [], marker="o", ls="", ms=4.2, mfc=GRADE[g], mec=INK2, mew=0.35, label=g) for g in "ABCD"], title="HOLC grade", ncol=4,
          loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=5.5, borderaxespad=0.2, columnspacing=0.8, handletextpad=0.1)
tag(a1, "a"); tag(a2, "b"); tag(a3, "c")
d = C.dropna(subset=["dT"])
rho, p = spearmanr(d.dtreecov, d.dT); a4.axhline(0, color=INK2, lw=0.5); a4.axvline(0, color=INK2, lw=0.5)
a4.scatter(d.dtreecov, d.dT, s=17, color=C_TREE, edgecolor=INK2, linewidth=0.35, zorder=3)
a4.set(ylabel="Grade D − grade A,\nair temperature (°C)"); a4.text(0.36, 0.90, ("Spearman ρ = %.2f" % rho).replace("-", "−"), transform=a4.transAxes, fontsize=5.5)
tag(a4, "d")
rho2, p2 = spearmanr(d.dtreecov, d.dcool); a5.axhline(0, color=INK2, lw=0.5); a5.axvline(0, color=INK2, lw=0.5)
a5.scatter(d.dtreecov, d.dcool, s=17, color=C_TREE, edgecolor=INK2, linewidth=0.35, zorder=3)
a5.set(xlabel="Grade D − grade A,\ntree cover of blocks (pp)", ylabel="Grade D − grade A,\nvegetation effect (°C)"); a5.text(0.30, 0.88, ("Spearman ρ = %.2f" % rho2).replace("-", "−"), transform=a5.transAxes, fontsize=5.5)
tag(a5, "e")
fig.savefig(EXP + "fig/R3_4_cooling_21cities.png", dpi=220); fig.savefig(EXP + "fig/R3_4_cooling_21cities.pdf")
neg = d[d.cool_A < 0]
S = dict(n_cities=len(C), n_with_A=len(d), D_warmer=int((d.dT > 0).sum()), D_warmer_ci=int((d.dT_lo > 0).sum()), D_cooler_ci=int((d.dT_hi < 0).sum()),
         dT_median=float(d.dT.median()), dT_q25=float(d.dT.quantile(.25)), dT_q75=float(d.dT.quantile(.75)), dT_mean=float(d.dT.mean()),
         monotonic=int(((d.T_A < d.T_B) & (d.T_B < d.T_C) & (d.T_C < d.T_D)).sum()),
         cooling_cities_all=int((C.cool_D < 0).sum()), warming_cities=list(C[C.cool_D > 0].city), cooling_with_A=len(neg),
         weaker_in_D=int((neg.dcool > 0.005).sum()), weaker_in_D_ci=int((neg.dcool_lo > 0).sum()),
         coolA_median=float(-neg.cool_A.median()), coolD_median=float(-neg.cool_D.median()),
         tree_share_of_effect=float((neg[["cool_tree_A", "cool_tree_B", "cool_tree_C", "cool_tree_D"]].sum().sum()) / (neg[["cool_A", "cool_B", "cool_C", "cool_D"]].sum().sum())),
         rho_tree_dT=float(rho), p_tree_dT=float(p), rho_tree_dcool=float(rho2), p_tree_dcool=float(p2),
         treecov_D_minus_A_median=float(d.dtreecov.median()))
json.dump(S, open(EXP + "out/tables/c34_summary.json", "w"), indent=1); print(json.dumps(S, indent=1))
