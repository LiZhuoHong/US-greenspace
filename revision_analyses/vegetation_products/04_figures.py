"""Figures of the comparison with urban vegetation products (Nature style, manuscript colours)."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import os, json, warnings
import numpy as np, pandas as pd, rasterio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from affine import Affine
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from nature_style import *
warnings.filterwarnings("ignore")
DATA = config.DATA
E15 = config.W15
EXP = config.W24
F = EXP + "fig/"; os.makedirs(F, exist_ok=True)
P = np.load(EXP + "out/pooled.npz"); T = pd.read_csv(EXP + "out/tables/table_agreement.csv").set_index(["product", "ours"])
Hh = pd.read_csv(EXP + "out/tables/table_holc_by_product.csv").set_index("product"); D = pd.read_csv(EXP + "out/tables/city_summary.csv")
C_TCC, C_ETCC, C_META, C_NDVI = "#EC8590", "#A8324A", "#5B7DB1", "#7A5FA8"
D_TREE, D_SHRUB, D_GRASS = "#4C7300", "#9C6F1C", "#A8A800"                    # darker outlines for the class colours
NAME = {"tcc": "NLCD tree canopy cover", "etcc": "Enhanced urban tree canopy cover", "meta3": "Meta canopy height ≥ 3 m", "meta5": "Meta canopy height ≥ 5 m",
        "wc_tree": "WorldCover tree class", "glc_tree": "GLC_FCS10 tree classes", "ndvi": "Sentinel-2 NDVI"}


def save(fig, name):
    fig.savefig(F + name + ".png"); fig.savefig(F + name + ".pdf"); plt.close(fig)


def density(ax, key, xl, yl, ndvi=False):
    h = P["dens_" + key].astype(float).T                                       # rows = ours, cols = product
    im = ax.imshow(np.where(h > 0, h, np.nan), origin="lower", extent=(0, 102, 0, 102), cmap=SEQ_T, norm=LogNorm(vmin=1e2, vmax=h.max()), interpolation="nearest", aspect="auto")
    cen = np.arange(51) * 2 + 1; n = h.sum(0); m = (h * cen[:, None]).sum(0) / np.maximum(n, 1); k = n > 2e4
    ax.plot(cen[k], m[k], color=C_LINE, lw=1.0, label="Mean of this study")
    if not ndvi: ax.plot([0, 100], [0, 100], color=INK, lw=0.5, ls=(0, (3, 2)), label="1:1")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_xlabel(xl); ax.set_ylabel(yl)
    if ndvi: ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1.0"])
    px, py = key.split("__"); t = T.loc[(px, py)]
    ax.text(0.04, 0.96, f"r = {t.r_pixel:.2f}\nn = {t.n_pixels / 1e6:.0f} million pixels", transform=ax.transAxes, va="top", ha="left", fontsize=6)
    return im


# ---------------------------------------------------------------- Fig a: agreement with products built for urban vegetation
fig = plt.figure(figsize=(W2, 126 * MM)); gs = fig.add_gridspec(2, 3)
ax = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]
for a_, key, xl, yl, lt, ttl, nd in ((ax[0], "tcc__tree", "NLCD tree canopy cover (%)", "Tree fraction, this study (%)", "a", "NLCD tree canopy cover (30 m)", False),
                                     (ax[1], "etcc__tree", "Enhanced tree canopy cover, 2011 (%)", "Tree fraction, this study (%)", "b", "Enhanced urban tree canopy cover (30 m)", False),
                                     (ax[2], "meta3__tree", "Area with canopy height ≥ 3 m (%)", "Tree fraction, this study (%)", "c", "Meta canopy height (1 m)", False),
                                     (ax[3], "ndvi__veg", "Sentinel-2 summer NDVI", "Vegetation fraction, this study (%)", "d", "Sentinel-2 NDVI (10 m)", True)):
    im = density(a_, key, xl, yl, nd); tag(a_, lt, ttl)
ax[0].legend(loc="lower right", fontsize=5.5, handlelength=1.6)
cb = fig.colorbar(im, ax=ax[3], fraction=0.045, pad=0.02); cb.set_label("Pixels per bin", fontsize=6); cb.outline.set_linewidth(0.4); cb.ax.tick_params(width=0.4, length=2, labelsize=5.5)
# e: mean tree cover, product against this study on the same pixels
rows = [("tcc", C_TCC), ("etcc", C_ETCC), ("meta3", C_META), ("meta5", C_META), ("wc_tree", C_WC)]
for i, (p, c) in enumerate(rows):
    t = T.loc[(p, "tree")]; y = len(rows) - 1 - i
    ax[4].plot([t.mean_product, t.mean_ours], [y, y], color=INK2, lw=0.5, zorder=1)
    ax[4].scatter(t.mean_product, y, s=22, color=c, edgecolor=INK2, linewidth=0.3, zorder=3)
    ax[4].scatter(t.mean_ours, y, s=22, color=C_TREE, edgecolor=INK2, linewidth=0.3, marker="D", zorder=2)
    ax[4].annotate(f"{t.mean_product:.1f}", (t.mean_product, y), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=5.5)
SHORT = {"tcc": "NLCD tree\ncanopy cover", "etcc": "Enhanced tree\ncanopy cover", "meta3": "Meta height\n≥ 3 m", "meta5": "Meta height\n≥ 5 m", "glc_tree": "GLC_FCS10\ntree classes", "wc_tree": "WorldCover\ntree class"}
ax[4].set_yticks(range(len(rows))); ax[4].set_yticklabels([SHORT[p] for p, _ in rows][::-1], fontsize=5.5); ax[4].set_ylim(-0.6, len(rows) - 0.3)
ax[4].set_xlim(0, 42); ax[4].set_xlabel("Mean tree cover in city cores (%)"); tag(ax[4], "e", "Mean tree cover")
ax[4].legend(handles=[Line2D([], [], marker="o", ls="", color="#bdbdbd", markeredgecolor=INK2, markeredgewidth=0.3, markersize=4.5, label="Product"),
                      Line2D([], [], marker="D", ls="", color=C_TREE, markeredgecolor=INK2, markeredgewidth=0.3, markersize=4.5, label="This study")],
             loc="lower left", fontsize=5.5, handletextpad=0.2, borderaxespad=0.3)
# f: city-level correlations
box = [("tcc", "tree", C_TCC, "NLCD canopy cover – tree"), ("etcc", "tree", C_ETCC, "Enhanced canopy cover – tree"), ("meta3", "tree", C_META, "Meta height ≥ 3 m – tree"),
       ("ndvi", "veg", C_NDVI, "NDVI – all vegetation"), ("ndvi", "shrub", C_SHRUB, "NDVI – shrub"), ("ndvi", "grass", C_GRASS, "NDVI – grass")]
for i, (px, py, c, lab) in enumerate(box):
    v = D[f"r_{px}__{py}"].dropna().values
    bp = ax[5].boxplot(v, positions=[i], widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=0.8), boxprops=dict(facecolor=c, edgecolor=INK2, linewidth=0.4),
                       whiskerprops=dict(color=INK2, lw=0.4), capprops=dict(color=INK2, lw=0.4))
ax[5].axhline(0, color=INK2, lw=0.4); ax[5].set_xticks(range(len(box))); ax[5].set_xticklabels([b[3] for b in box], fontsize=5.5, rotation=32, ha="right", rotation_mode="anchor")
ax[5].set_ylabel("Pixel-level r within each city"); ax[5].set_ylim(-0.2, 1); tag(ax[5], "f", "Agreement city by city")
for a_ in ax: a_.set_box_aspect(1)
save(fig, "fig24_a_agreement")

# ---------------------------------------------------------------- Fig b: what greenness and canopy products do not separate
fig = plt.figure(figsize=(W2, 118 * MM)); gs = fig.add_gridspec(2, 2); ax = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
nc_ = P["ndvi_comp"]; cen = -0.2 + 0.05 * (np.arange(nc_.shape[0]) + 0.5); k = nc_[:, 0] > 5e4
bot = np.zeros(k.sum())
for j, (c, lab) in enumerate(((C_TREE, "Tree"), (C_SHRUB, "Shrub"), (C_GRASS, "Grass")), 1):
    v = nc_[k, j] / nc_[k, 0]; ax[0].bar(cen[k], v, 0.044, bottom=bot, color=c, label=lab, **EDGE); bot += v
ax[0].set_xlabel("Sentinel-2 summer NDVI"); ax[0].set_ylabel("Mean cover in this study (%)"); ax[0].set_ylim(0, 100); ax[0].legend(loc="upper left", ncol=1)
tag(ax[0], "a", "What a given NDVI value contains")
x = -0.2 + 0.01 * (np.arange(120) + 0.5); pure = P["ndvi_pure"].astype(float)
for j, (c, dc, lab) in enumerate(((C_TREE, D_TREE, "≥ 80% tree"), (C_SHRUB, D_SHRUB, "≥ 80% shrub"), (C_GRASS, D_GRASS, "≥ 80% grass"), ("#d9d9d9", "#7f7f7f", "≤ 2% vegetation"))):
    y = pure[j] / pure[j].sum() / 0.01
    ax[1].fill_between(x, y, color=c, alpha=0.45, lw=0); ax[1].plot(x, y, color=dc, lw=0.9, label=f"{lab} (n = {pure[j].sum() / 1e6:.1f} M)")
ax[1].set_xlim(-0.1, 1); ax[1].set_ylim(0, None); ax[1].set_xlabel("Sentinel-2 summer NDVI"); ax[1].set_ylabel("Density"); ax[1].legend(loc="upper left", fontsize=5.5)
tag(ax[1], "b", "NDVI of 30-m pixels dominated by one type")
sh = P["ndvi_share"].astype(float); kk = sh.sum(1) > 5e4; q = {}
cs = np.cumsum(sh, 1) / np.maximum(sh.sum(1, keepdims=True), 1); edges = (np.arange(21) + 0.5) / 20 * 100
for qq in (0.1, 0.25, 0.5, 0.75, 0.9): q[qq] = np.array([edges[np.searchsorted(cs[i], qq)] if kk[i] else np.nan for i in range(len(cs))]).clip(0, 100)
ax[2].fill_between(cen[kk], q[0.1][kk], q[0.9][kk], color=C_TREE, alpha=0.25, lw=0, label="10th–90th percentile")
ax[2].fill_between(cen[kk], q[0.25][kk], q[0.75][kk], color=C_TREE, alpha=0.6, lw=0, label="Interquartile range")
ax[2].plot(cen[kk], q[0.5][kk], color=D_TREE, lw=1.0, label="Median"); ax[2].set_ylim(0, 100); ax[2].set_xlim(cen[kk].min() - 0.03, cen[kk].max() + 0.03)
ax[2].set_xlabel("Sentinel-2 summer NDVI"); ax[2].set_ylabel("Tree share of vegetation, this study (%)"); ax[2].legend(loc="upper left", fontsize=5.5)
tag(ax[2], "c", "Tree share of the vegetation at a given NDVI")
w = 0.38; lab = [f"{10 * i}–{10 * i + 10}" for i in range(10)]
for off, key, hatch in ((-w / 2 - 0.02, "comp_tcc", None), (w / 2 + 0.02, "comp_etcc", "////")):
    cm = P[key].astype(float); cm[9] += cm[10]; cm = cm[:10]; bot = np.zeros(10)
    for j, c in enumerate((C_TREE, C_SHRUB, C_GRASS), 1):
        v = cm[:, j] / np.maximum(cm[:, 0], 1); ax[3].bar(np.arange(10) + off, v, w, bottom=bot, color=c, hatch=hatch, **EDGE); bot += v
ax[3].set_xticks(range(10)); ax[3].set_xticklabels(lab, fontsize=5.2); ax[3].set_ylim(0, 128); ax[3].set_yticks([0, 20, 40, 60, 80, 100]); ax[3].set_xlabel("Tree canopy cover in the product (%)"); ax[3].set_ylabel("Mean cover in this study (%)")
ax[3].legend(handles=[Patch(facecolor=C_TREE, label="Tree", **EDGE), Patch(facecolor=C_SHRUB, label="Shrub", **EDGE), Patch(facecolor=C_GRASS, label="Grass", **EDGE),
                      Patch(facecolor="white", label="NLCD tree canopy cover", **EDGE), Patch(facecolor="white", hatch="////", label="Enhanced urban tree canopy cover", **EDGE)], loc="upper left", fontsize=5.5, ncol=2)
tag(ax[3], "d", "What a given canopy-cover value contains")
save(fig, "fig24_b_composition")

# ---------------------------------------------------------------- Fig c: HOLC gradients by product
fig, ax = plt.subplots(1, 3, figsize=(W2, 62 * MM)); xg = np.arange(4)


def gline(a_, p, c, lab, mk="o", dx=0.0, ls="-"):
    h = Hh.loc[p]; m = np.array([h[f"mean_{g}"] for g in "ABCD"]); lo = np.array([h[f"lo_{g}"] for g in "ABCD"]); hi = np.array([h[f"hi_{g}"] for g in "ABCD"])
    a_.errorbar(xg + dx, m, yerr=[m - lo, hi - m], color=c, marker=mk, ms=3.6, lw=1.0, ls=ls, capsize=1.5, elinewidth=0.6, markeredgecolor=INK2, markeredgewidth=0.3, label=lab)


for dx, (p, c, lab, mk) in zip((-0.09, -0.03, 0.03, 0.09), (("tree", C_TREE, "This study, tree", "D"), ("tcc", C_TCC, "NLCD tree canopy cover", "o"),
                                                         ("etcc", C_ETCC, "Enhanced urban tree canopy cover (2011)", "s"), ("meta3", C_META, "Meta canopy height ≥ 3 m", "^"))):
    gline(ax[0], p, c, lab, mk, dx)
ax[0].set_ylabel("Tree cover (%)"); ax[0].set_ylim(0, 48); ax[0].legend(loc="lower left", fontsize=5.3); tag(ax[0], "a", "Tree canopy, four sources")
h = Hh.loc["ndvi"]; m = np.array([h[f"mean_{g}"] for g in "ABCD"]) / 100; lo = np.array([h[f"lo_{g}"] for g in "ABCD"]) / 100; hi = np.array([h[f"hi_{g}"] for g in "ABCD"]) / 100
ax[1].errorbar(xg, m, yerr=[m - lo, hi - m], color=C_NDVI, marker="o", ms=3.6, lw=1.0, capsize=1.5, elinewidth=0.6, markeredgecolor=INK2, markeredgewidth=0.3)
ax[1].set_ylabel("Sentinel-2 summer NDVI"); ax[1].set_ylim(0.3, 0.7); tag(ax[1], "b", "Greenness")
for dx, (p, c, lab, mk) in zip((-0.06, 0, 0.06), (("tree", C_TREE, "Tree", "D"), ("shrub", C_SHRUB, "Shrub", "s"), ("grass", C_GRASS, "Grass", "o"))):
    gline(ax[2], p, c, lab, mk, dx)
ax[2].set_ylabel("Cover in this study (%)"); ax[2].set_ylim(0, 40); ax[2].legend(loc="upper right", fontsize=5.5); tag(ax[2], "c", "The same neighbourhoods by type")
for a_ in ax:
    a_.set_xticks(xg); a_.set_xticklabels(list("ABCD")); a_.set_xlabel("HOLC grade"); a_.set_xlim(-0.4, 3.4)
    for t_, g in zip(a_.get_xticklabels(), "ABCD"): t_.set_bbox(dict(facecolor=GRADE[g], edgecolor="none", boxstyle="round,pad=0.25"))
save(fig, "fig24_c_holc")

# ---------------------------------------------------------------- Fig d: one city, six layers on the same grid
ex = "Philadelphia__PA"
a, b, t, s2 = (np.load(E15 + f"out/agg/{ex}.npz"), np.load(E15 + f"out/anc/{ex}.npz"), np.load(EXP + f"out/tiles/{ex}.npz"), np.load(EXP + f"out/s2/{ex}.npz"))
cls = a["cls"].astype(float) / 36; nr, nc = cls.shape[1:]; r0, c0, w = max(0, nr // 2 - 230), max(0, nc // 2 - 230), 460; sl = (slice(r0, r0 + w), slice(c0, c0 + w))
with rasterio.open(DATA + "NLCD2024-data/Annual_NLCD_LndCov_2024_CU_C1V1.tif") as n: ncrs, nt = n.crs, n.transform
t30 = Affine(30, 0, nt.c + int(b["col0"]) * 30, 0, -30, nt.f - int(b["row0"]) * 30)
with rasterio.open(EXP + "data/enhanced_tcc/EnhancedTCC2011_cbUA2020_COG.tif") as s, WarpedVRT(s, crs=ncrs, transform=t30, width=nc, height=nr, resampling=Resampling.bilinear) as v:
    e = v.read(1).astype(float)
e[e > 100] = np.nan; tcc = b["tcc_match"].astype(float); tcc[tcc > 100] = np.nan; water = b["lc_match"] == 11
m3 = np.where(t["meta"][0] >= 890, 100.0 * t["meta"][2] / np.maximum(t["meta"][0], 1), np.nan)
SEQ_G.set_bad("#c9d6e6")
fig = plt.figure(figsize=(W2, 132 * MM)); gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 0.04]); axs = [fig.add_subplot(gs[i, 2 * j:2 * j + 2]) for i in range(2) for j in range(3)]
for a_, arr, lt, ttl in ((axs[0], cls[:5].sum(0), "a", "Tree fraction, this study"), (axs[1], tcc, "b", f"NLCD tree canopy cover, {int(b['naip_year'])}"), (axs[2], e, "c", "Enhanced urban tree canopy cover, 2011"),
                         (axs[3], m3, "d", "Meta canopy height ≥ 3 m"), (axs[5], cls[5:].sum(0), "f", "Shrub + grass fraction, this study")):
    im = a_.imshow(np.where(water, np.nan, arr)[sl], cmap=SEQ_G, vmin=0, vmax=100, interpolation="nearest"); tag(a_, lt, ttl); frame(a_)
im2 = axs[4].imshow(np.where(water, np.nan, s2["ndvi"])[sl], cmap=SEQ_G, vmin=0, vmax=0.9, interpolation="nearest"); tag(axs[4], "e", f"Sentinel-2 summer NDVI, {int(s2['year'])}"); frame(axs[4])
scalebar(axs[0], 2000 / 30, "2 km", 20, w - 24)
cax = fig.add_subplot(gs[2, 0:2]); cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.set_label("Cover within the 30-m pixel (%), panels a–d and f"); cb.outline.set_linewidth(0.4); cb.ax.tick_params(width=0.5, length=2)
cax = fig.add_subplot(gs[2, 2:4]); cb = fig.colorbar(im2, cax=cax, orientation="horizontal"); cb.set_label("NDVI, panel e"); cb.outline.set_linewidth(0.4); cb.ax.tick_params(width=0.5, length=2)
save(fig, "fig24_d_example")
print("figures written")
