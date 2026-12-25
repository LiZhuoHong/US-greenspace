"""Supplementary Fig. 1: where each city's mapped vegetation sits in the NLCD legend.
a  per-city vegetation area, split by the NLCD class group of the 30-m pixel it falls in
b  map: circle size = mapped vegetation area, colour = share located in NLCD developed classes
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import sys, numpy as np, pandas as pd, geopandas as gpd, rasterio, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.colors import BoundaryNorm, ListedColormap
from pyproj import Transformer
warnings.filterwarnings("ignore")
EXP = config.W15
DATA = config.DATA
from nature_style import *

d = pd.read_csv(EXP + "out/tables/city_summary.csv")
d["dev"] = d.veg_in_dev_km2_match; d["nat"] = d.veg_in_nat_km2_match; d["oth"] = d.veg_km2 - d.dev - d.nat
d["dev_pct"] = 100 * d.dev / d.veg_km2
d = d.sort_values("veg_km2", ascending=False).reset_index(drop=True)
name = lambda c: c.replace("__", ", ").replace("_", " ")
C_DEV, C_NAT, C_OTH = "#EC8590", C_TREE, "#d9d9d9"

fig = plt.figure(figsize=(W2, 190 * MM))
gs = fig.add_gridspec(3, 1, height_ratios=[0.42, 1.0, 2.25])
at, ab, am = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
x = np.arange(len(d)); CUT = 210
for ax in (at, ab):
    ax.bar(x, d.dev, width=0.85, color=C_DEV, linewidth=0)
    ax.bar(x, d.nat, bottom=d.dev, width=0.85, color=C_NAT, linewidth=0)
    ax.bar(x, d.oth, bottom=d.dev + d.nat, width=0.85, color=C_OTH, linewidth=0)
    ax.set_xlim(-1, len(d)); ax.set_xticks([])
ab.set_ylim(0, CUT); at.set_ylim(CUT, d.veg_km2.max() * 1.05)
at.spines["bottom"].set_visible(False); at.set_yticks([500, 1000, 1500]); at.set_yticklabels(["500", "1,000", "1,500"])
ab.set_xlabel("City (ordered by mapped vegetation area)"); ab.set_ylabel("Mapped vegetation area (km²)", y=0.72)
k = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=5, linestyle="none", color="black", mew=0.6, clip_on=False)
at.plot([0], [0], transform=at.transAxes, **k); ab.plot([0], [1], transform=ab.transAxes, **k)
lab = {"Los_Angeles__CA": (16, 5), "Chicago__IL": (16, -8), "Detroit__MI": (16, 0), "Atlanta__GA": (70, 9), "Philadelphia__PA": (44, -3),
       "Boston__MA": (-34, 22), "Seattle__WA": (4, 30), "Miami__FL": (6, 34), "Houston__TX": (26, 12), "Manhattan__NY": (-8, 24),
       "San_Francisco__CA": (12, 13), "Phoenix__AZ": (-4, 14)}
for c, (dx, dy) in lab.items():
    if c not in set(d.city): continue
    i = int(d.index[d.city == c][0]); v = d.veg_km2[i]; ax = at if v > CUT else ab
    ax.annotate(name(c), (i, v), xytext=(dx, dy), textcoords="offset points", fontsize=6, ha="left" if (dx >= 10 and dy < 20) else "center", va="center" if dy < 10 else "bottom",
                arrowprops=dict(arrowstyle="-", lw=0.4, color="black", shrinkA=0, shrinkB=1))
at.legend(handles=[Patch(facecolor=C_DEV, label="In NLCD developed classes", **EDGE), Patch(facecolor=C_NAT, label="In NLCD forest, shrub/scrub, or grassland classes", **EDGE),
                   Patch(facecolor=C_OTH, label="In other NLCD classes (planted, wetland, barren, water)", **EDGE)], loc="upper right", frameon=False)
tag(at, "a", "")

# map
with rasterio.open(DATA + "NLCD2024-data/Annual_NLCD_LndCov_2024_CU_C1V1.tif") as n:
    ncrs, nt = n.crs, n.transform
xs, ys = [], []
for c in d.city:
    b = np.load(EXP + f"out/anc/{c}.npz")
    xs.append(nt.c + (int(b["col0"]) + int(b["nc"]) / 2) * 30); ys.append(nt.f - (int(b["row0"]) + int(b["nr"]) / 2) * 30)
d["x"], d["y"] = xs, ys
st = gpd.read_file(EXP + "data/states/cb_2018_us_state_20m.shp")
st = st[~st.STUSPS.isin(["AK", "HI", "PR"])].to_crs(ncrs)
st.plot(ax=am, facecolor="white", edgecolor="#9a9a9a", linewidth=0.35)
st.dissolve().plot(ax=am, facecolor="none", edgecolor="#4d4d4d", linewidth=0.6)
bins = [0, 50, 65, 80, 90, 100.001]
cols = ["#ffffff", "#f8d5d9", "#EC8590", "#c8505f", "#7d1f2c"]
cm, nm = ListedColormap(cols), BoundaryNorm(bins, 5)
size = lambda a: 8 + 3.2 * np.sqrt(a)
o = d.sort_values("veg_km2", ascending=False)
am.scatter(o.x, o.y, s=size(o.veg_km2), c=o.dev_pct, cmap=cm, norm=nm, edgecolor="#333333", linewidth=0.35, zorder=3)
am.set_aspect("equal"); am.axis("off")
x0, x1 = am.get_xlim(); y0, y1 = am.get_ylim()
h1 = [Line2D([], [], marker="o", ls="none", markerfacecolor="white", markeredgecolor="#333333", markeredgewidth=0.4, markersize=np.sqrt(size(a)), label=f"{a:,}") for a in (25, 100, 500, 1500)]
l1 = am.legend(handles=h1, title="Mapped vegetation area (km²)", loc="lower left", bbox_to_anchor=(0.0, 0.0), frameon=False, labelspacing=1.1, borderpad=0.6)
am.add_artist(l1)
labs = ["< 50", "50 – 65", "65 – 80", "80 – 90", "> 90"]
h2 = [Line2D([], [], marker="o", ls="none", markerfacecolor=c, markeredgecolor="#333333", markeredgewidth=0.4, markersize=6, label=l) for c, l in zip(cols[::-1], labs[::-1])]
am.legend(handles=h2, title="Share in NLCD developed classes (%)", loc="lower left", bbox_to_anchor=(0.24, 0.0), frameon=False)
bx, by = x0 + 0.60 * (x1 - x0), y0 + 0.035 * (y1 - y0)
am.plot([bx, bx + 1e6], [by, by], color="black", lw=0.8); am.text(bx + 5e5, by + 0.012 * (y1 - y0), "1,000 km", ha="center", va="bottom", fontsize=6)
tag(am, "b", "")
for ext in ("png", "pdf"):
    fig.savefig(EXP + f"fig/figS1_vegetation_by_nlcd_group.{ext}")
print("cities", len(d), "| veg total", round(d.veg_km2.sum()), "| share in developed: pooled", round(100 * d.dev.sum() / d.veg_km2.sum(), 1),
      "median", round(d.dev_pct.median(), 1), "IQR", d.dev_pct.quantile([.25, .75]).round(1).tolist(), "| bins", np.histogram(d.dev_pct, bins)[0].tolist(),
      "| top", [(name(c), round(v)) for c, v in zip(d.city[:5], d.veg_km2[:5])], "| n above cut", int((d.veg_km2 > CUT).sum()))
