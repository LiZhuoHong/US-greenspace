"""Supplementary Fig. 28: why higher exposure goes with lower income and education in a few cities (tables of 27b_urban_form.py)."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import sys, warnings
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
warnings.filterwarnings("ignore")
from nature_style import *
DATA = config.DATA; EXP = config.WORK; T = EXP + "out/tables/"; FIG = EXP + "fig/"
TR = pd.read_csv(T + "c35_tracts.csv"); CV = pd.read_csv(T + "c35_city.csv"); PL = pd.read_csv(T + "c35_pooled.csv"); pc = "pattern_paper"
PCOL = {"Inc+/Edu+": "#90C5BF", "Inc+/Edu-": "#E0D961", "Inc-/Edu+": "#bdbdbd", "Inc-/Edu-": "#EC8590"}
PLAB = {"Inc+/Edu+": "Inc$^{+}$/Edu$^{+}$", "Inc+/Edu-": "Inc$^{+}$/Edu$^{-}$", "Inc-/Edu+": "Inc$^{-}$/Edu$^{+}$", "Inc-/Edu-": "Inc$^{-}$/Edu$^{-}$"}
name = lambda c: c.split("__")[0].replace("_", " ")
FW, FH = 183.0, 138.0; fig = plt.figure(figsize=(FW * MM, FH * MM))
def AX(x, y, w, h): return fig.add_axes([x / FW, 1 - (y + h) / FH, w / FW, h / FH])   # mm from the top-left corner
# ---- a-d: Manhattan tracts
city = "Manhattan__NY"; g = gpd.read_file(DATA + f"Redlining_city_tile/{city}/Census2024-tract/{city}_tract.shp")[["STATEFP", "COUNTYFP", "TRACTCE", "geometry"]]
g["tkey"] = g.STATEFP.astype(int).astype(str) + "_" + g.COUNTYFP.astype(int).astype(str) + "_" + g.TRACTCE.astype(int).astype(str); m = g.merge(TR[TR.city == city], on="tkey", how="inner").to_crs(32618); print("Manhattan tracts mapped", len(m), "of", (TR.city == city).sum())
maps = [("tot", "Greenspace exposure (%)", SEQ_G, 100), ("income_s_1", "Income (US$ thousand)", SEQ_T, 1e-3), ("bcov", "Building coverage (%)", "Greys", 100), ("park1k", "Park land within 1 km (%)", SEQ_G, 100)]
for k, (c, lab, cm, f) in enumerate(maps):
    a = AX(3 + k * 45.5, 6, 41, 58); v = m[c].values.astype(float) * f; lo, hi = [float(x) for x in np.nanpercentile(v, [2, 98])]
    m.assign(v=v).plot(column="v", ax=a, cmap=cm, vmin=lo, vmax=hi, linewidth=0.08, edgecolor="#8c8c8c"); a.set_axis_off(); a.set_aspect("equal")
    ca = AX(3 + k * 45.5 + 6, 66, 29, 1.8); cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(lo, hi), cmap=cm), cax=ca, orientation="horizontal"); cb.outline.set_linewidth(0.4)
    ca.set_xlabel(lab, fontsize=6.5, labelpad=1.5); ca.tick_params(labelsize=5.5, width=0.4, length=2, pad=1.5); fig.text((3 + k * 45.5) / FW, 1 - 4.5 / FH, "abcd"[k], fontsize=8, fontweight="bold", va="center")
    if k == 0: fig.text((3 + 5) / FW, 1 - 4.5 / FH, "Manhattan map area, New York", fontsize=6.5, va="center")
# ---- e: all cities, income component of the disparity vector against the within-city correlation of income and population density
a = AX(13, 86, 44, 40); a.axhline(0, color=INK2, lw=0.5); a.axvline(0, color=INK2, lw=0.5)
for p in ("Inc+/Edu+", "Inc+/Edu-", "Inc-/Edu+", "Inc-/Edu-"):
    d = CV[CV[pc] == p]; a.scatter(d.r_linc_bcov, d.tot_dy, s=16 if p == "Inc-/Edu-" else 9, color=PCOL[p], edgecolor=INK2, linewidth=0.3, zorder=3 if p == "Inc-/Edu-" else 2, label=f"{PLAB[p]} ({len(d)})")
OFF = {"Houston__TX": ((5, 0), "left", "center"), "Manhattan__NY": ((5, -1), "left", "center"), "Jacksonville__FL": ((-5, -1), "right", "center"), "St._Petersburg__FL": ((0, -6), "center", "top")}
for _, r in CV[(CV[pc] == "Inc-/Edu-") & (CV.tot_len > 0.09)].iterrows(): o = OFF[r.city]; a.annotate(name(r.city), (r.r_linc_bcov, r.tot_dy), xytext=o[0], textcoords="offset points", fontsize=5.5, ha=o[1], va=o[2])
rs = CV[["r_linc_bcov", "tot_dy"]].dropna(); from scipy import stats; rho = stats.spearmanr(rs.r_linc_bcov, rs.tot_dy)[0]
a.text(0.03, 0.02, f"Spearman $\\rho$ = {rho:.2f}\n{len(rs)} cities", transform=a.transAxes, ha="left", va="bottom", fontsize=6, linespacing=1.1)
a.set(xlabel="Correlation of tract income with building coverage", ylabel="Income component of\nthe disparity vector"); a.set_ylim(-0.29, 0.43); a.set_xlim(-0.95, 1.0); a.legend(loc="upper right", fontsize=5.5, borderaxespad=0.0, handletextpad=0.1, frameon=False); tag(a, "e")
# ---- f: tracts of the ten Inc-/Edu- cities by quintile of exposure
a = AX(73, 86, 44, 40); Z = TR.merge(CV[["city", pc]], on="city"); Z = Z[Z[pc] == "Inc-/Edu-"].copy(); Z["q"] = Z.groupby("city").tot.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
for c in ("income_s_1", "dens", "bcov", "park1k", "dist_centre_km"): Z["rk_" + c] = Z.groupby("city")[c].rank(pct=True) * 100
ser = [("income_s_1", "Income", "#236b64", "o"), ("bcov", "Building coverage", "#4d4d4d", "s"), ("dens", "Population density", "#EC8590", "^"), ("park1k", "Park land within 1 km", C_TREE, "D")]
for c, lab, col, mk in ser:
    q = Z.groupby("q")["rk_" + c].mean(); a.plot(q.index, q.values, color=col, lw=1.2, marker=mk, ms=4, mec=INK2, mew=0.4, label=lab)
a.axhline(50, color=INK2, lw=0.4, ls=(0, (3, 2))); a.set(xticks=range(5), xlim=(-0.3, 4.3), ylim=(30, 84), xlabel="Fifth of tracts by greenspace exposure", ylabel="Mean within-city percentile rank"); a.set_xticklabels(["1\n(lowest)", "2", "3", "4", "5\n(highest)"], fontsize=5.5)
a.legend(loc="upper center", ncol=2, fontsize=5.5, borderaxespad=0.0, columnspacing=0.8, handletextpad=0.3, frameon=False); tag(a, "f", f"{Z.city.nunique()} Inc$^{{-}}$/Edu$^{{-}}$ cities")
# ---- g: the ten cities, components of the disparity vector before and after the part of exposure associated with building coverage and population density is removed (27e_vector_adjusted.py)
a = AX(141, 86, 39, 40); VA = pd.read_csv(T + "c35_vector_adjusted.csv"); VA = VA[VA.pattern_paper == "Inc-/Edu-"].sort_values("len0").reset_index(drop=True); a.axvline(0, ymax=0.82, color=INK2, lw=0.5)
for i, r in VA.iterrows():
    for off, c0, c1, mk, col in ((0.16, r.dy0, r.dy_form, "o", "#236b64"), (-0.16, r.dx0, r.dx_form, "s", "#E4B460")):
        a.plot([c0, c1], [i + off] * 2, color=INK2, lw=0.5, zorder=1); a.plot(c0, i + off, mk, ms=3.6, mfc="white", mec=col, mew=0.9, zorder=2); a.plot(c1, i + off, mk, ms=3.6, mfc=col, mec=INK2, mew=0.3, zorder=3)
a.set_yticks(range(len(VA))); a.set_yticklabels([name(c) for c in VA.city], fontsize=5.5); a.set_ylim(-0.6, len(VA) + 1.5); a.set_xlim(-0.25, 0.12); a.set_xlabel("Component of the disparity vector"); a.tick_params(axis="y", length=0)
hd = [Line2D([], [], marker="o", ls="", ms=3.6, mfc="#236b64", mec=INK2, mew=0.3, label="Income"), Line2D([], [], marker="s", ls="", ms=3.6, mfc="#E4B460", mec=INK2, mew=0.3, label="Education"), Line2D([], [], marker="o", ls="", ms=3.6, mfc="white", mec=INK2, mew=0.9, label="As in Fig. 4"), Line2D([], [], marker="o", ls="", ms=3.6, mfc=INK2, mec=INK2, mew=0.3, label="Adjusted for building\ncoverage and density")]
a.legend(handles=hd, loc="upper left", ncol=2, fontsize=5.2, borderaxespad=0.0, columnspacing=0.6, handletextpad=0.1, frameon=False); tag(a, "g")
for e in ("pdf", "png"): fig.savefig(FIG + f"R3_5_inc_edu_pattern.{e}")
print("done")
