"""Supplementary Fig. 31: exposure computed household by household against the block values; panel c uses the statistic of Fig. 2c."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import glob, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from nature_style import *
EXP = config.WORK; T = EXP + "out/tables/"; FIG = EXP + "fig/"
FC = {"tree": C_TREE, "shrub": C_SHRUB, "grass": C_GRASS}
use = ["city", "pop", "n_res", "uni_tree", "hh_tree", "area_km2", "uni_km2"]
D = pd.concat([pd.read_csv(f, usecols=use) for f in sorted(glob.glob(EXP + "out/household/*__*.csv"))], ignore_index=True)
D = D[(D["pop"] > 0) & (D.n_res > 0)].dropna()
GM = pd.read_csv(T + "c12_grade_means.csv"); TAU = pd.read_csv(T + "c12_paper_stat.csv")
fig, ax = plt.subplots(1, 3, figsize=(W2, 62 * MM), gridspec_kw=dict(width_ratios=[1.12, 1, 1]))
a = ax[0]
hb = a.hexbin(D.uni_tree * 100, D.hh_tree * 100, gridsize=70, extent=(0, 80, 0, 80), cmap=SEQ_G, norm=LogNorm(vmin=1, vmax=2e4), linewidths=0, mincnt=1)
a.plot([0, 80], [0, 80], color=INK2, lw=0.5, ls=(0, (4, 3)))
a.set(xlim=(0, 80), ylim=(0, 80), xlabel="Union of 1-km household circles (%)", ylabel="Mean of the exposures of\nindividual households (%)", aspect="equal")
r = np.corrcoef(D.uni_tree, D.hh_tree)[0, 1]; mad = np.average((D.uni_tree - D.hh_tree).abs(), weights=D["pop"]) * 100
a.text(0.05, 0.95, f"Tree exposure\nn = {len(D):,} blocks\nr = {r:.3f}\nmean |diff.| = {mad:.2f} pp", transform=a.transAxes, va="top", fontsize=6)
cb = fig.colorbar(hb, ax=a, shrink=0.55, pad=0.02, aspect=18); cb.set_label("Blocks per bin", fontsize=6); cb.ax.tick_params(labelsize=5.5, width=0.4, length=2); cb.outline.set_linewidth(0.4)
tag(a, "a")
a = ax[1]; x = np.arange(4)
for form in ("tree", "shrub", "grass"):
    for d, ls, mk, mf in (("uni", "-", "o", FC[form]), ("hh", (0, (2, 2)), "s", "white")):
        v = GM[(GM.definition == d) & (GM.form == form)].iloc[0][list("ABCD")].values.astype(float)
        a.plot(x + (0.07 if d == "hh" else -0.07), v, ls=ls, color=INK2, lw=0.7, marker=mk, ms=4.2, mfc=mf, mec=INK2, mew=0.5, zorder=3 if d == "uni" else 4)
    a.text(3.25, GM[(GM.definition == "uni") & (GM.form == form)].iloc[0]["D"], form.capitalize(), va="center", fontsize=6)
a.plot([], [], ls="-", color=INK2, lw=0.7, marker="o", ms=4.2, mfc="#bdbdbd", mec=INK2, mew=0.5, label="Union of household circles")
a.plot([], [], ls=(0, (2, 2)), color=INK2, lw=0.7, marker="s", ms=4.2, mfc="white", mec=INK2, mew=0.5, label="Mean of household exposures")
a.set(xticks=x, xlim=(-0.4, 3.9), ylim=(0, 30), xlabel="HOLC grade", ylabel="Population-weighted exposure (%)"); a.set_xticklabels(list("ABCD"))
a.legend(loc="upper right", fontsize=5.5, borderaxespad=0.1); tag(a, "b")
a = ax[2]; w = TAU[TAU.form.isin(FC)].pivot_table(index=["city", "form"], columns="definition", values="tau").dropna().reset_index()
lo, hi = -0.6, 0.4
print("tau range", w.stored.min(), w.stored.max(), w.hh.min(), w.hh.max(), "| outside limits:", int(((w.stored < lo) | (w.stored > hi) | (w.hh < lo) | (w.hh > hi)).sum()))
a.axhline(0, color="#bdbdbd", lw=0.4); a.axvline(0, color="#bdbdbd", lw=0.4); a.plot([lo, hi], [lo, hi], color=INK2, lw=0.5, ls=(0, (4, 3)))
for form in ("grass", "shrub", "tree"):
    q = w[w.form == form]; a.scatter(q.stored, q.hh, s=9, color=FC[form], edgecolor=INK2, linewidth=0.3, label=f"{form.capitalize()} (r = {np.corrcoef(q.stored, q.hh)[0, 1]:.3f})", zorder=3)
a.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Kendall's $\\tau$, block values of the manuscript", ylabel="Kendall's $\\tau$, mean of household exposures", aspect="equal")
a.legend(loc="upper left", fontsize=5.5, borderaxespad=0.1, handletextpad=0.2); tag(a, "c")
for e in ("pdf", "png"): fig.savefig(FIG + f"R1_2_household_exposure.{e}")
