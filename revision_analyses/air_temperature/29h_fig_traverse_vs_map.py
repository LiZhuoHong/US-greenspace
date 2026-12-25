"""Evening traverse measurements (public Heat Watch files) beside the predicted evening air temperature map.

usage: 29h_fig_traverse_vs_map.py <folder with the unpacked OSF traverse files> <out name> <city> [<city> ...]
One row per city: left, the measurements along the routes; right, the predicted map; same colour scale within a row.
Black outline: HOLC-graded areas (graded census blocks dissolved).
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import glob, os, re, sys, warnings
import numpy as np, geopandas as gpd, rasterio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
warnings.filterwarnings("ignore")
from nature_style import *
matplotlib.rcParams["figure.constrained_layout.use"] = False
OSF, NAME, CITIES = sys.argv[1], sys.argv[2], sys.argv[3:]
ROOT = config.DATA.rstrip('/'); EXP = config.WORK
SRC = dict(lynchburg="vfic_lynchburg_richmond/*lynchburg*", san_francisco="san_francisco/*day_1*")
ST = {"asheville": "NC", "atlanta": "GA", "brockton": "MA", "brooklyn": "NY", "cedar_rapids": "IA", "charlotte": "NC", "columbus": "OH", "durham": "NC", "jacksonville": "FL", "knoxville": "TN",
      "little_rock": "AR", "lynchburg": "VA", "manhattan": "NY", "nashville": "TN", "oklahoma_city": "OK", "omaha": "NE", "philadelphia": "PA", "san_diego": "CA", "san_francisco": "CA", "spokane": "WA", "toledo": "OH"}
folders = {re.sub(r"__[A-Z]{2}$", "", f).lower(): f for f in os.listdir(ROOT + "/Redlining_city_tile")}
CMAP = plt.get_cmap("RdYlBu_r"); BG = "#e6e6e6"
data = []
for c in CITIES:
    with rasterio.open(f"{config.TEMP}/{c}_predicted_temperature_pm.tif") as s:
        T = s.read(1).astype(float); tr = s.transform; crs = s.crs
    ok = np.isfinite(T); rr, cc = np.where(ok); r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1; T = T[r0:r1, c0:c1]
    x0, y1 = tr * (c0, r0); x1, y0 = tr * (c1, r1)
    p = gpd.read_file(sorted(glob.glob(f"{OSF}/{SRC.get(c, c + '/*')}_x/*pm_trav*.shp"))[0]); vc = [k for k in p.columns if k.lower() in ("t_f", "temp_f")][0]
    p["T"] = (p[vc].astype(float) - 32) * 5 / 9; p = p[(p["T"] > -20) & (p["T"] < 55)].to_crs(crs).cx[x0:x1, y0:y1]
    g = gpd.read_file(glob.glob(f"{ROOT}/Redlining_city_tile/{folders[c]}/Census2020/*_block-level-GE-city-level-redline.shp")[0], columns=["grade"])
    g = g[g["grade"].isin(list("ABCD"))].to_crs(crs); g["geometry"] = g.buffer(0); g = gpd.GeoSeries([g.unary_union], crs=crs)
    data.append(dict(c=c, T=T, ext=(x0, x1, y0, y1), p=p, g=g, asp=1 / np.cos(np.deg2rad((y0 + y1) / 2)), wh=((x1 - x0) * np.cos(np.deg2rad((y0 + y1) / 2))) / (y1 - y0)))
    print(c, "points", len(p), "extent km %.1f x %.1f" % ((x1 - x0) * 111.32 * np.cos(np.deg2rad((y0 + y1) / 2)), (y1 - y0) * 110.57), flush=True)
# layout in mm: two map columns of equal width, heights from each city's aspect
WMM, LM, GAP, CBW, RM, TOP, BOT, VG = 183.0, 3.0, 3.0, 2.2, 12.0, 6.0, 8.0, 8.0
pw = (WMM - LM - GAP - 4.0 - CBW - RM) / 2; hs = [pw / d["wh"] for d in data]; HMM = TOP + sum(hs) + VG * (len(data) - 1) + BOT
fig = plt.figure(figsize=(WMM * MM, HMM * MM)); y = HMM - TOP; letters = iter("abcdefgh")
for d, h in zip(data, hs):
    y -= h; x0, x1, y0, y1 = d["ext"]; lo, hi = np.nanpercentile(d["p"]["T"], [2, 98]); lo, hi = np.floor(lo * 2) / 2, np.ceil(hi * 2) / 2
    axs = [fig.add_axes([(LM + k * (pw + GAP)) / WMM, y / HMM, pw / WMM, h / HMM]) for k in (0, 1)]
    for a in axs:
        a.set_facecolor(BG); a.set(xticks=[], yticks=[])
        for sp in a.spines.values(): sp.set_visible(True); sp.set_linewidth(0.4)
    axs[0].scatter(d["p"].geometry.x, d["p"].geometry.y, c=d["p"]["T"], s=1.6, cmap=CMAP, vmin=lo, vmax=hi, linewidths=0, rasterized=True, zorder=2)
    im = axs[1].imshow(d["T"], extent=(x0, x1, y0, y1), cmap=CMAP, vmin=lo, vmax=hi, interpolation="nearest", zorder=1, aspect="auto")
    for a in axs:
        d["g"].boundary.plot(ax=a, color=INK, linewidth=0.3, zorder=3, aspect=None)
        a.set_aspect("auto"); a.set(xlim=(x0, x1), ylim=(y0, y1))
        km = 5 if (x1 - x0) * 111.32 / d["asp"] > 22 else 2; dx = km / (111.32 / d["asp"]); xs = x0 + 0.04 * (x1 - x0); ys = y0 + 0.04 * (y1 - y0)
        a.plot([xs, xs + dx], [ys, ys], color=INK, lw=1.0, zorder=5); a.text(xs + dx / 2, ys + 0.012 * (y1 - y0), f"{km} km", ha="center", va="bottom", fontsize=5.5, zorder=5)
    nm = d["c"].replace("_", " ").title() + ", " + ST[d["c"]]
    tag(axs[0], next(letters), f"{nm}: evening traverse measurements (n = {len(d['p']):,})"); tag(axs[1], next(letters), f"{nm}: predicted evening air temperature")
    cax = fig.add_axes([(LM + 2 * pw + GAP + 2.0) / WMM, (y + 0.15 * h) / HMM, CBW / WMM, 0.7 * h / HMM]); cb = fig.colorbar(im, cax=cax); cb.set_label("Air temperature (°C)", fontsize=6); cb.ax.tick_params(labelsize=5.5, length=2); cb.outline.set_linewidth(0.4)
    y -= VG
fig.legend(handles=[Line2D([], [], color=INK, lw=0.6, label="HOLC-graded neighborhoods")], loc="lower center", bbox_to_anchor=(0.46, 0.0), fontsize=6, handlelength=1.6)
fig.savefig(EXP + f"fig/{NAME}.png", dpi=300); fig.savefig(EXP + f"fig/{NAME}.pdf", dpi=450); print("saved", NAME, "%.0f x %.0f mm" % (WMM, HMM))
