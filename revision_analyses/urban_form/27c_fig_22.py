"""Supplementary Fig. 27: HOLC grade, urban form, income and education (tables of 27b_urban_form.py)."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from nature_style import *
EXP = config.WORK; T = EXP + "out/tables/"; FIG = EXP + "fig/"
FC = {"tree": C_TREE, "shrub": C_SHRUB, "grass": C_GRASS}
RG = pd.read_csv(T + "c22_regression.csv"); SL = pd.read_csv(T + "c22_slopes.csv"); TC = pd.read_csv(T + "c22_terciles.csv"); SD = pd.read_csv(T + "c22_strata_q_dens_blk_tree.csv")
fig, ax = plt.subplots(2, 3, figsize=(W2, 118 * MM))
# a: D - A by growth form across the three specifications
a = ax[0, 0]; a.axhline(0, color=INK2, lw=0.5); models = ["M0", "M1", "M2"]
for j, f in enumerate(("tree", "shrub", "grass")):
    r = RG[(RG.outcome == f + " cover") & (RG.term == "gD")].set_index("model").loc[models]; xx = np.arange(3) + (j - 1) * 0.22
    a.errorbar(xx, r.coef, yerr=1.96 * r.se, fmt="o", ms=4.8, mfc=FC[f], mec=INK2, mew=0.4, ecolor=INK2, elinewidth=0.6, capsize=0, label=f.capitalize() + ("s" if f != "grass" else ""))
a.set(xticks=np.arange(3), xlim=(-0.5, 2.5), ylabel="Grade D − grade A, cover (pp)"); a.set_xticklabels(["City\nfixed effects", "+ density,\nbuilt form", "+ income,\neducation"], fontsize=5.5)
a.legend(loc="lower right", fontsize=5.5, borderaxespad=0.2); tag(a, "a")
# b: tree cover by grade within quintiles of population density
a = ax[0, 1]; xq = np.arange(5)
for g in "ABCD": a.plot(xq, SD[g].values, color=GRADE[g], lw=1.3, marker="o", ms=4, mec=INK2, mew=0.4, label=g)
a.set(xticks=xq, xlim=(-0.3, 4.3), ylim=(0, None), xlabel="Quintile of population density within city", ylabel="Tree cover of blocks (%)"); a.set_xticklabels(["1\n(least dense)", "2", "3", "4", "5\n(most dense)"], fontsize=5.5)
a.legend(title="HOLC grade", loc="upper right", ncol=2, fontsize=5.5, borderaxespad=0.1); tag(a, "b")
# c: tree cover by grade within terciles of income and of education
a = ax[0, 2]; off = {"income": 0, "education": 3.6}
for by in ("income", "education"):
    q = TC[(TC.by == by) & (TC.outcome == "tree cover")].sort_values("tercile")
    for g in "ABCD": a.plot(np.arange(3) + off[by], q[g].values, color=GRADE[g], lw=1.3, marker="o", ms=4, mec=INK2, mew=0.4, label=g if by == "income" else None)
a.set(xticks=[0, 1, 2, 3.6, 4.6, 5.6], xlim=(-0.4, 6.0), ylim=(0, None), ylabel="Tree cover of blocks (%)"); a.set_xticklabels(["low", "mid", "high", "low", "mid", "high"], fontsize=5.5)
a.text(1, -0.20, "Tract income", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=6.5); a.text(4.6, -0.20, "Tract education", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=6.5); tag(a, "c")
# d, e, f: income slope within each grade for trees, shrubs and grass; filled: grade, income and education only; open: urban form added
for k, f in enumerate(("tree", "shrub", "grass")):
    a = ax[1, k]; a.axhline(0, color=INK2, lw=0.5)
    for v, x0 in (("inc", 0), ("edu", 5)):
        for mi, (m, filled) in enumerate((("without urban form", True), ("with urban form", False))):
            q = SL[(SL.outcome == f + " cover") & (SL["var"] == v) & (SL.model == m) & SL.grade.isin(list("ABCD"))].set_index("grade").loc[list("ABCD")]
            for i, g in enumerate("ABCD"):
                a.errorbar(x0 + i + (mi - 0.5) * 0.34, q.slope[g], yerr=1.96 * q.se[g], fmt="o" if filled else "s", ms=4.6 if filled else 4.0, mfc=GRADE[g] if filled else "white", mec=GRADE[g] if not filled else INK2, mew=0.4 if filled else 1.0, ecolor=INK2, elinewidth=0.6, capsize=0)
    a.set(xticks=[0, 1, 2, 3, 5, 6, 7, 8], xlim=(-0.7, 8.7), ylabel=f"Change in {f} cover (pp)"); a.set_xticklabels(list("ABCD") * 2, fontsize=6)
    a.text(1.5, -0.14, "per doubling of income", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=6.5); a.text(6.5, -0.14, "per year of education", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=6.5)
    tag(a, "def"[k], {"tree": "Trees", "shrub": "Shrubs", "grass": "Grass"}[f])
    if k == 0: a.legend(handles=[Line2D([], [], marker="o", ls="", ms=4.6, mfc="#bdbdbd", mec=INK2, mew=0.4, label="grade, income, education"), Line2D([], [], marker="s", ls="", ms=4.0, mfc="white", mec="#8c8c8c", mew=1.0, label="+ density and built form")], loc="upper right", fontsize=5.5, borderaxespad=0.1)
for e in ("pdf", "png"): fig.savefig(FIG + f"R2_2_urban_form.{e}")
print("done")
