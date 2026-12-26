"""Supplementary Fig. 32: tree cover by distance from HOLC boundaries."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nature_style import *
EXP = config.WORK; T = EXP + "out/tables/"; FIG = EXP + "fig/"
B = pd.read_csv(T + "c13_boundary_bins.csv"); B = B[(B.n_tree > 0) & (B.bin <= 10)]; B["v"] = B.tree / B.n_tree * 100
L = "ABCD"
fig, a = plt.subplots(figsize=(110 * MM, 72 * MM)); a.axvline(0, color=INK2, lw=0.5, ls=(0, (4, 3)))
for hi, lo in ((1, 2), (2, 3), (3, 4)):
    up = B[(B.grade == hi) & (B.other == lo)].pivot(index="city", columns="bin", values="v"); dn = B[(B.grade == lo) & (B.other == hi)].pivot(index="city", columns="bin", values="v")
    ok = up.dropna().index.intersection(dn.dropna().index); up, dn = up.loc[ok], dn.loc[ok]
    for tab, sign, g in ((up, -1, hi), (dn, 1, lo)):
        xs = sign * (tab.columns.values * 30 - 15); m = tab.mean().values; se = tab.std().values / np.sqrt(len(tab)) * 1.96
        o = np.argsort(xs); a.fill_between(xs[o], (m - se)[o], (m + se)[o], color=GRADE[L[g - 1]], alpha=0.3, lw=0)
        a.plot(xs[o], m[o], color=GRADE[L[g - 1]], lw=1.3, marker="o", ms=3, mec=INK2, mew=0.3)
        a.text(sign * 318, m[np.argmax(np.abs(xs))], L[g - 1], ha="right" if sign < 0 else "left", va="center", fontsize=7, fontweight="bold")
    print(f"{L[hi-1]}|{L[lo-1]} cities with complete 300-m profiles: {len(ok)}")
a.set(xlim=(-360, 360), xticks=[-300, -150, 0, 150, 300], xlabel="Distance from the HOLC boundary (m)", ylabel="Tree cover (%)"); a.set_xticklabels(["300", "150", "0", "150", "300"])
yl = a.get_ylim(); a.set_ylim(yl[0], yl[1] + 0.06 * (yl[1] - yl[0]))
a.text(0.25, 0.985, "higher-grade side", transform=a.transAxes, ha="center", va="top", fontsize=6.5, color=INK2); a.text(0.75, 0.985, "lower-grade side", transform=a.transAxes, ha="center", va="top", fontsize=6.5, color=INK2)
for e in ("pdf", "png"): fig.savefig(FIG + f"Boundary_profile.{e}")
