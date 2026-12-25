"""Tables (CSV + one JSON of headline numbers) and figures of the comparison with NLCD (Supplementary Note 1)."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import os, json, glob, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, LogNorm, BoundaryNorm

warnings.filterwarnings("ignore")
EXP = config.W15
T, F = EXP + "out/tables/", EXP + "fig/"
os.makedirs(F, exist_ok=True)

NLCD_NAME = {11: "Open water", 21: "Developed, open space", 22: "Developed, low intensity",
             23: "Developed, medium intensity", 24: "Developed, high intensity", 31: "Barren land",
             41: "Deciduous forest", 42: "Evergreen forest", 43: "Mixed forest", 52: "Shrub/scrub",
             71: "Grassland/herbaceous", 81: "Pasture/hay", 82: "Cultivated crops",
             90: "Woody wetlands", 95: "Emergent herbaceous wetlands"}
NLCD_COL = {11: "#466b9f", 21: "#dec5c5", 22: "#d99282", 23: "#eb0000", 24: "#ab0000", 31: "#b3ac9f",
            41: "#68ab5f", 42: "#1c5f2c", 43: "#b5c58f", 52: "#ccb879", 71: "#dfdfc2", 81: "#dcd939",
            82: "#ab6c28", 90: "#b8d9eb", 95: "#6c9fb8"}
ORDER = [21, 22, 23, 24, 41, 42, 43, 52, 71, 81, 82, 90, 95, 31, 11]
NAT, DEV = [41, 42, 43, 52, 71], [21, 22, 23, 24]

d = pd.read_csv(T + "city_summary.csv")
g = pd.read_csv(T + "city_grade_summary.csv")
P = np.load(EXP + "out/pooled.npz")
s = d.sum(numeric_only=True)
H = {"n_cities": int(len(d)), "naip_years": {int(k): int(v) for k, v in d.naip_year.value_counts().sort_index().items()}}

# ---------- Table 2: area accounting ----------
H.update(core_km2=s.core_km2, veg_km2=s.veg_km2, tree_km2=s.tree_km2, shrub_km2=s.shrub_km2,
         grass_km2=s.grass_km2, veg_share_core=100 * s.veg_km2 / s.core_km2)
for t in ("match", "2021", "2024"):
    H[f"nlcd_nat_km2_{t}"] = s[f"nlcd_nat_km2_{t}"]
    H[f"veg_in_nat_km2_{t}"] = s[f"veg_in_nat_km2_{t}"]
    H[f"veg_in_dev_km2_{t}"] = s[f"veg_in_dev_km2_{t}"]
    H[f"veg_outside_nat_km2_{t}"] = s.veg_km2 - s[f"veg_in_nat_km2_{t}"]
    H[f"veg_outside_nat_pct_{t}"] = 100 * (1 - s[f"veg_in_nat_km2_{t}"] / s.veg_km2)
    H[f"veg_in_dev_pct_{t}"] = 100 * s[f"veg_in_dev_km2_{t}"] / s.veg_km2
    H[f"veg_outside_wide_pct_{t}"] = 100 * (1 - s[f"veg_in_wide_km2_{t}"] / s.veg_km2)
for nm in ("tree", "shrub", "grass"):
    H[f"{nm}_in_dev_pct"] = 100 * s[f"{nm}_in_dev_km2_match"] / s[f"{nm}_km2"]
    H[f"{nm}_in_nat_pct"] = 100 * s[f"{nm}_in_nat_km2_match"] / s[f"{nm}_km2"]
city_out = 100 * (1 - d.veg_in_nat_km2_match / d.veg_km2)
H["city_outside_nat_pct_median"] = float(city_out.median())
H["city_outside_nat_pct_iqr"] = [float(city_out.quantile(.25)), float(city_out.quantile(.75))]
rng = np.random.default_rng(1)
bs = []
for _ in range(2000):                       # bootstrap over cities
    i = rng.integers(0, len(d), len(d))
    bs.append(100 * (1 - d.veg_in_nat_km2_match.values[i].sum() / d.veg_km2.values[i].sum()))
H["veg_outside_nat_pct_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

# ---------- Table 3: composition of each NLCD class ----------
lc = P["lc_match"]
rows = []
for c in ORDER:
    px, tr, sh, gr, vm = lc[c]
    if px == 0:
        continue
    rows.append(dict(code=c, nlcd_class=NLCD_NAME[c], area_km2=px * 9e-4, share_of_core_pct=100 * px / lc[:, 0].sum(),
                     tree_pct=100 * tr / px, shrub_pct=100 * sh / px, grass_pct=100 * gr / px,
                     veg_pct=100 * (tr + sh + gr) / px, our_veg_km2=(tr + sh + gr) * 9e-4,
                     share_of_our_veg_pct=100 * (tr + sh + gr) / lc[:, 1:4].sum(),
                     pixels_veg_majority_pct=100 * vm / px))
t3 = pd.DataFrame(rows)
t3.to_csv(T + "table_nlcd_class_composition.csv", index=False)
H["dev_px_veg_majority_pct"] = float(100 * lc[DEV, 4].sum() / lc[DEV, 0].sum())
H["dev_share_core_pct"] = float(100 * lc[DEV, 0].sum() / lc[:, 0].sum())
H["nat_share_core_pct"] = float(100 * lc[NAT, 0].sum() / lc[:, 0].sum())
H["dev_mean_veg_pct"] = float(100 * lc[DEV, 1:4].sum() / lc[DEV, 0].sum())

# ---------- Table 4: year sensitivity ----------
t4 = pd.DataFrame([dict(nlcd_year={"match": "matched to NAIP year", "2021": "2021 for all cities", "2024": "2024 for all cities"}[t],
                        nlcd_natural_veg_km2=H[f"nlcd_nat_km2_{t}"], our_veg_outside_km2=H[f"veg_outside_nat_km2_{t}"],
                        our_veg_outside_pct=H[f"veg_outside_nat_pct_{t}"], our_veg_in_developed_pct=H[f"veg_in_dev_pct_{t}"])
                   for t in ("match", "2021", "2024")])
t4.to_csv(T + "table_year_sensitivity.csv", index=False)

# ---------- Table 5: scale ----------
rows = []
for m in (1, 2, 5, 10, 30):
    rows.append(dict(block_m=m, tree_km2=s[f"dom_tree_km2_{m}m"], shrub_km2=s[f"dom_shrub_km2_{m}m"],
                     grass_km2=s[f"dom_grass_km2_{m}m"], veg_majority_km2=s[f"vegmaj_km2_{m}m"],
                     tree_pct=100 * s[f"dom_tree_km2_{m}m"] / s.tree_km2, shrub_pct=100 * s[f"dom_shrub_km2_{m}m"] / s.shrub_km2,
                     grass_pct=100 * s[f"dom_grass_km2_{m}m"] / s.grass_km2))
t5 = pd.DataFrame(rows)
t5.to_csv(T + "table_scale_effect.csv", index=False)

# ---------- Table 6: HOLC gradients by product ----------
PROD = [("ours_tree", "This study, tree (0.6 m)"), ("nlcd_tcc", "NLCD tree canopy cover (30 m)"),
        ("wc_tree", "ESA WorldCover tree (10 m)"), ("ours30_tree", "This study relabelled at 30 m, tree"),
        ("ours_shrub", "This study, shrub (0.6 m)"), ("wc_shrub", "ESA WorldCover shrub (10 m)"),
        ("ours30_shrub", "This study relabelled at 30 m, shrub"),
        ("ours_grass", "This study, grass (0.6 m)"), ("wc_grass", "ESA WorldCover grass (10 m)"),
        ("ours30_grass", "This study relabelled at 30 m, grass"),
        ("ours_veg", "This study, all vegetation (0.6 m)"), ("nlcd_class_veg", "NLCD natural vegetation classes (30 m)"),
        ("nlcd_pervious", "NLCD pervious fraction (100 - impervious)"), ("wc_veg", "ESA WorldCover tree+shrub+grass (10 m)")]
pv = {k: g.pivot(index="city", columns="grade", values=k) for k, _ in PROD}
rows = []
for k, name in PROD:
    w = pv[k]
    full = w.dropna()
    ad = w[["A", "D"]].dropna()
    mono = ((full.A > full.B) & (full.B > full.C) & (full.C > full.D)).mean() * 100
    r = dict(product=name, key=k, n_cities_A_and_D=len(ad), A_gt_D_pct=100 * (ad.A > ad.D).mean(),
             median_A_minus_D=(ad.A - ad.D).median(), strictly_declining_pct=mono, n_cities_all4=len(full))
    for gr in "ABCD":
        r[f"mean_{gr}"] = w[gr].mean()
    rows.append(r)
t6 = pd.DataFrame(rows)
t6.to_csv(T + "table_holc_by_product.csv", index=False)

# ---------- Table 7: agreement with continuous products ----------
ht = P["h_tree_tcc"]; hv = P["h_veg_perv"]
def hstats(h):
    x = np.arange(101)[:, None] * np.ones((1, 101)); y = np.ones((101, 1)) * np.arange(101)[None]
    n = h.sum(); mx, my = (h * x).sum() / n, (h * y).sum() / n
    cov = (h * (x - mx) * (y - my)).sum() / n
    sx, sy = np.sqrt((h * (x - mx) ** 2).sum() / n), np.sqrt((h * (y - my) ** 2).sum() / n)
    return dict(n_pixels=int(n), mean_ours=mx, mean_other=my, r=cov / sx / sy, rmse=np.sqrt((h * (x - y) ** 2).sum() / n))
H["tree_vs_tcc"] = hstats(ht); H["veg_vs_perv"] = hstats(hv)
H["city_r_tree_tcc_median"] = float(d.r_tree_tcc.median())
H["city_r_tree_tcc_iqr"] = [float(d.r_tree_tcc.quantile(.25)), float(d.r_tree_tcc.quantile(.75))]
ct_ours, ct_tcc = 100 * d.tree_km2_tccvalid / (d.core_km2 * d.tcc_valid_share), 100 * d.tcc_km2 / (d.core_km2 * d.tcc_valid_share)
H["city_tree_cover_r"] = float(np.corrcoef(ct_ours, ct_tcc)[0, 1])
H["city_tree_cover_bias_tcc_minus_ours"] = float((ct_tcc - ct_ours).mean())
H["tcc_km2"], H["tree_km2_tccvalid"] = s.tcc_km2, s.tree_km2_tccvalid
H["perv_km2"] = s.perv_km2
H["wc_tree_km2"], H["wc_shrub_km2"], H["wc_grass_km2"] = s.wc_tree_km2, s.wc_shrub_km2, s.wc_grass_km2

# ---------- EnviroAtlas MULC (independent 1-m reference) ----------
# MULC groups; agriculture (80) is kept apart because cropland is not a greenspace class in our legend
MUL = {"non": [10, 20, 30], "tree": [40, 82, 91], "shrub": [52], "grass": [70, 92], "ag": [80]}
mrows, conf_all = [], np.zeros((4, 5))
for f in sorted(glob.glob(EXP + "out/mulc/*.npz")):
    z = np.load(f)
    base = os.path.basename(f)[:-4]
    comm = base.split("__")[-1]; city = base[:-(len(comm) + 2)]
    codes = list(z["mulc_codes"]); conf = z["conf"].astype(float)[:, 1:]            # ours(9) x mulc(10)
    og = [[0], [1, 2, 3, 4, 5], [6, 7], [8]]
    mg = [[codes.index(c) for c in MUL[k]] for k in ("non", "tree", "shrub", "grass", "ag")]
    c5 = np.array([[conf[np.ix_(a, b)].sum() for b in mg] for a in og])
    if c5.sum() < 1e6:
        continue
    ag_share = 100 * c5[:, 4].sum() / c5.sum()
    c4 = c5[:, :4]; n = c4.sum()                     # agriculture pixels left out of the comparison
    vv = c4[1:, 1:].sum(); ww = c4[1:3, 1:3].sum()
    row = dict(city=city, community=comm, valid_km2=c5.sum() / 1e6, mulc_agriculture_pct=ag_share,
               ours_veg_pct=100 * c4[1:].sum() / n, mulc_veg_pct=100 * c4[:, 1:].sum() / n,
               ours_tree_pct=100 * c4[1].sum() / n, mulc_tree_pct=100 * c4[:, 1].sum() / n,
               ours_shrub_pct=100 * c4[2].sum() / n, mulc_shrub_pct=100 * c4[:, 2].sum() / n,
               ours_woody_pct=100 * c4[1:3].sum() / n, mulc_woody_pct=100 * c4[:, 1:3].sum() / n,
               ours_grass_pct=100 * c4[3].sum() / n, mulc_grass_pct=100 * c4[:, 3].sum() / n,
               veg_nonveg_agreement_pct=100 * (c4[0, 0] + vv) / n,
               veg_users_acc=100 * vv / c4[1:].sum(), veg_producers_acc=100 * vv / c4[:, 1:].sum(),
               woody_users_acc=100 * ww / c4[1:3].sum(), woody_producers_acc=100 * ww / c4[:, 1:3].sum(),
               grass_users_acc=100 * c4[3, 3] / c4[3].sum(), grass_producers_acc=100 * c4[3, 3] / c4[:, 3].sum(),
               n_km2=n / 1e6)
    nv = z["nvalid"].astype(float); ok = nv >= 890
    if ok.sum() > 500:
        mw = sum(z["mulc_counts"][i].astype(float) for i in mg[1] + mg[2])[ok] / nv[ok]
        mvg = sum(z["mulc_counts"][i].astype(float) for i in mg[1] + mg[2] + mg[3])[ok] / nv[ok]
        ow = z["our_counts"][:7].astype(float).sum(0)[ok] / nv[ok]
        ov = z["our_counts"].astype(float).sum(0)[ok] / nv[ok]
        row.update(r30_woody=np.corrcoef(mw, ow)[0, 1], r30_veg=np.corrcoef(mvg, ov)[0, 1],
                   rmse30_woody=100 * np.sqrt(np.mean((mw - ow) ** 2)), rmse30_veg=100 * np.sqrt(np.mean((mvg - ov) ** 2)))
    mrows.append(row); conf_all += c5
mul = pd.DataFrame(mrows)
if len(mul):
    mul.to_csv(T + "table_enviroatlas_by_city.csv", index=False)
    c4 = conf_all[:, :4]; n = c4.sum(); vv = c4[1:, 1:].sum(); ww = c4[1:3, 1:3].sum()
    H["mulc"] = dict(n_cities=int(len(mul)), n_communities=int(mul.community.nunique()), valid_km2=float(conf_all.sum() / 1e6),
                     agriculture_pct=float(100 * conf_all[:, 4].sum() / conf_all.sum()),
                     ag_mapped_as=[float(x) for x in 100 * conf_all[:, 4] / conf_all[:, 4].sum()],
                     ours_veg_pct=float(100 * c4[1:].sum() / n), mulc_veg_pct=float(100 * c4[:, 1:].sum() / n),
                     ours_woody_pct=float(100 * c4[1:3].sum() / n), mulc_woody_pct=float(100 * c4[:, 1:3].sum() / n),
                     ours_tree_pct=float(100 * c4[1].sum() / n), mulc_tree_pct=float(100 * c4[:, 1].sum() / n),
                     ours_shrub_pct=float(100 * c4[2].sum() / n), mulc_shrub_pct=float(100 * c4[:, 2].sum() / n),
                     ours_grass_pct=float(100 * c4[3].sum() / n), mulc_grass_pct=float(100 * c4[:, 3].sum() / n),
                     veg_agreement_pct=float(100 * (c4[0, 0] + vv) / n),
                     veg_users=float(100 * vv / c4[1:].sum()), veg_producers=float(100 * vv / c4[:, 1:].sum()),
                     woody_users=float(100 * ww / c4[1:3].sum()), woody_producers=float(100 * ww / c4[:, 1:3].sum()),
                     grass_users=float(100 * c4[3, 3] / c4[3].sum()), grass_producers=float(100 * c4[3, 3] / c4[:, 3].sum()),
                     city_r_veg=float(np.corrcoef(mul.ours_veg_pct, mul.mulc_veg_pct)[0, 1]),
                     city_r_woody=float(np.corrcoef(mul.ours_woody_pct, mul.mulc_woody_pct)[0, 1]),
                     city_r_grass=float(np.corrcoef(mul.ours_grass_pct, mul.mulc_grass_pct)[0, 1]),
                     r30_veg_median=float(mul.r30_veg.median()), r30_woody_median=float(mul.r30_woody.median()),
                     conf=conf_all.tolist())
    # reference-calibrated totals: ratio of reference to mapped area, bootstrap over cities
    cal = {}
    for nm, tot in (("veg", s.veg_km2), ("woody", s.tree_km2 + s.shrub_km2), ("grass", s.grass_km2)):
        a_map = (mul[f"ours_{nm}_pct"] * mul.n_km2 / 100).values; a_ref = (mul[f"mulc_{nm}_pct"] * mul.n_km2 / 100).values
        R = a_ref.sum() / a_map.sum(); bsr = []
        for _ in range(5000):
            i = rng.integers(0, len(mul), len(mul)); bsr.append(a_ref[i].sum() / a_map[i].sum())
        lo, hi = np.percentile(bsr, 2.5), np.percentile(bsr, 97.5)
        cal[nm] = dict(mapped_km2=float(tot), ratio=float(R), ratio_ci=[float(lo), float(hi)],
                       calibrated_km2=float(R * tot), calibrated_ci=[float(lo * tot), float(hi * tot)])
    H["calib"] = cal
json.dump(H, open(T + "headline_numbers.json", "w"), indent=1, default=float)

# =============================== FIGURES (Nature style, manuscript colours) ===============================
import sys
from nature_style import *
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def save(fig, name):
    fig.savefig(F + name + ".png"); fig.savefig(F + name + ".pdf"); plt.close(fig)


# Fig A: example city, everything on the same 30-m grid
ex = "Philadelphia__PA"
if os.path.exists(EXP + f"out/agg/{ex}.npz") and os.path.exists(EXP + f"out/anc/{ex}.npz"):
    a, b = np.load(EXP + f"out/agg/{ex}.npz"), np.load(EXP + f"out/anc/{ex}.npz")
    cls = a["cls"].astype(float) / 3600
    SEQ_G.set_bad("#c9d6e6")                       # open water masked in panel c
    nr, nc = cls.shape[1:]
    r0, c0, w = max(0, nr // 2 - 230), max(0, nc // 2 - 230), 460
    sl = (slice(r0, r0 + w), slice(c0, c0 + w))
    tree, veg = cls[:5].sum(0)[sl] * 100, cls.sum(0)[sl] * 100
    lcm = b["lc_match"][sl]; tcc = b["tcc_match"][sl].astype(float); imp = b["imp_match"][sl].astype(float)
    tcc[tcc > 100] = np.nan
    fig = plt.figure(figsize=(W2, 152 * MM))
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 0.2, 1, 0.04])
    ax = [[fig.add_subplot(gs[0, j]) for j in range(3)], [fig.add_subplot(gs[2, j]) for j in range(3)]]
    codes = [c for c in ORDER if (lcm == c).any()]
    idx = np.full(256, len(codes))
    for i, c in enumerate(codes): idx[c] = i
    ax[0][0].imshow(idx[lcm], cmap=ListedColormap([NLCD_COL[c] for c in codes] + ["#ffffff"]), vmin=0, vmax=len(codes), interpolation="nearest")
    lax = fig.add_subplot(gs[1, :]); lax.axis("off")
    lax.legend(handles=[Patch(facecolor=NLCD_COL[c], label=NLCD_NAME[c], **EDGE) for c in codes], loc="center", ncol=5,
               fontsize=5.5, title="NLCD land-cover classes in panel a", handlelength=1.0, handleheight=0.9)
    tag(ax[0][0], "a", "NLCD land-cover class")
    for axx, arr, lt, ttl in ((ax[0][1], veg, "b", "Vegetation fraction, this study"),
                              (ax[0][2], np.where(lcm == 11, np.nan, 100 - imp), "c", "Pervious fraction, NLCD (100 − impervious)"),
                              (ax[1][0], tree, "d", "Tree fraction, this study"),
                              (ax[1][1], tcc, "e", "Tree canopy cover, NLCD"),
                              (ax[1][2], (cls[5:].sum(0)[sl]) * 100, "f", "Shrub + grass fraction, this study")):
        im = axx.imshow(arr, cmap=SEQ_G, vmin=0, vmax=100, interpolation="nearest"); tag(axx, lt, ttl)
    for row in ax:
        for axx in row: frame(axx)
    scalebar(ax[0][0], 2000 / 30, "2 km", 20, w - 24)
    cax = fig.add_subplot(gs[3, 1]); cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Cover within the 30-m pixel (%)"); cb.outline.set_linewidth(0.4); cb.ax.tick_params(width=0.5, length=2)
    save(fig, "figA_example_city")

# Fig B: what each NLCD class contains
fig, ax = plt.subplots(figsize=(W2, 84 * MM))
y = np.arange(len(t3))[::-1]
left = np.zeros(len(t3))
for col, c, lab in (("tree_pct", C_TREE, "Tree"), ("shrub_pct", C_SHRUB, "Shrub"), ("grass_pct", C_GRASS, "Grass")):
    ax.barh(y, t3[col], left=left, color=c, height=0.66, label=lab, **EDGE); left += t3[col].values
ax.barh(y, 100 - left, left=left, color=C_NON, height=0.66, label="Not vegetation", **EDGE)
ax.text(102, len(t3) - 0.2, "Vegetated", fontsize=6, va="center", fontweight="bold")
ax.text(116, len(t3) - 0.2, "Area (share of cores)", fontsize=6, va="center", fontweight="bold")
for yi, (_, r) in zip(y, t3.iterrows()):
    ax.text(102, yi, f"{r.veg_pct:.0f}%", va="center", fontsize=6)
    ax.text(116, yi, f"{r.area_km2:,.0f} km² ({r.share_of_core_pct:.1f}%)", va="center", fontsize=6)
ax.set_yticks(y); ax.set_yticklabels(t3.nlcd_class); ax.set_xlim(0, 100); ax.set_ylim(-0.6, len(t3) + 0.25)
ax.set_xlabel("Composition of the NLCD class according to the 0.6-m map (% of area)")
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
fig.legend(loc="outside upper center", ncol=4)
save(fig, "figB_nlcd_class_composition")

# Fig C: where the mapped vegetation sits in the NLCD legend (NLCD's own legend colours)
grp = [("Developed, open space", [21], NLCD_COL[21], INK), ("Developed, low intensity", [22], NLCD_COL[22], INK),
       ("Developed, medium intensity", [23], NLCD_COL[23], "white"), ("Developed, high intensity", [24], NLCD_COL[24], "white"),
       ("Forest, shrub/scrub, grassland", NAT, NLCD_COL[41], INK),
       ("Other (planted, wetland, barren, water)", [81, 82, 90, 95, 31, 11, 12, 250, 0], "#d9d9d9", INK)]
fig, ax = plt.subplots(figsize=(W2, 52 * MM))
labs = ["All vegetation", "Tree", "Shrub", "Grass"]
vals = [lc[:, 1:4].sum(1), lc[:, 1], lc[:, 2], lc[:, 3]]
for yi, v in enumerate(vals[::-1]):
    left = 0
    for name, codes, c, tc in grp:
        sh = 100 * v[codes].sum() / v.sum()
        ax.barh(yi, sh, left=left, color=c, height=0.62, label=name if yi == 0 else None, **EDGE)
        if sh >= 5: ax.text(left + sh / 2, yi, f"{sh:.0f}%", ha="center", va="center", fontsize=6, color=tc)
        left += sh
ax.set_yticks(range(4)); ax.set_yticklabels(labs[::-1]); ax.set_xlim(0, 100)
ax.set_xlabel("Share of mapped vegetation area located in each NLCD class (%)")
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
fig.legend(loc="outside upper center", ncol=3)
save(fig, "figC_where_vegetation_sits")

# Fig D: agreement with NLCD continuous layers
fig, ax = plt.subplots(1, 2, figsize=(W2, 84 * MM))
for axx, h, xl, yl, st, lt in ((ax[0], ht, "Tree fraction of the 30-m pixel, this study (%)", "NLCD tree canopy cover (%)", H["tree_vs_tcc"], "a"),
                               (ax[1], hv, "Vegetation fraction of the 30-m pixel, this study (%)", "NLCD pervious fraction, 100 − impervious (%)", H["veg_vs_perv"], "b")):
    hh = h[:100, :100].reshape(50, 2, 50, 2).sum((1, 3))
    im = axx.imshow(np.where(hh.T > 0, hh.T, np.nan), origin="lower", extent=[0, 100, 0, 100], cmap=SEQ_T,
                    norm=LogNorm(vmin=max(1, hh.max() / 1e4), vmax=hh.max()), aspect="equal", interpolation="nearest")
    l1, = axx.plot([0, 100], [0, 100], color="black", lw=0.6, ls=(0, (4, 3)))
    xs = np.arange(101); m = (h * np.arange(101)[None]).sum(1) / np.maximum(h.sum(1), 1)
    l2, = axx.plot(xs[h.sum(1) > 500], m[h.sum(1) > 500], color=C_LINE, lw=1.2)
    axx.legend([l2, l1], ["Mean of the NLCD layer at each value of this study", "1:1 line"], loc="upper left", fontsize=5.5,
               frameon=True, facecolor="white", edgecolor="none", framealpha=0.85, borderpad=0.3)
    axx.set_xlabel(xl); axx.set_ylabel(yl); axx.set_xticks(range(0, 101, 20)); axx.set_yticks(range(0, 101, 20))
    tag(axx, lt, f"r = {st['r']:.2f}, RMSE = {st['rmse']:.1f} percentage points", off=-22)
    cb = fig.colorbar(im, ax=axx, shrink=0.8, pad=0.02, aspect=28); cb.set_label("Number of 30-m pixels")
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: {2: "100", 3: "1,000", 4: "10,000", 5: "100,000", 6: "1 million", 7: "10 million"}.get(int(round(np.log10(v))), f"{v:g}")))
    cb.ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(width=0.5, length=2, which="both")
save(fig, "figD_agreement_with_nlcd_continuous")

# Fig E: scale effect (single column)
fig, ax = plt.subplots(figsize=(W1, 68 * MM))
x = np.arange(4)
t5s = t5[t5.block_m.isin([5, 10, 30])]
ax.axhline(100, color="#999999", lw=0.5, ls=(0, (4, 3)), zorder=1)
for col, c, lab, va in (("tree_pct", C_TREE, "Tree", "center"), ("shrub_pct", C_SHRUB, "Shrub", "top"), ("grass_pct", C_GRASS, "Grass", "bottom")):
    yv = [100] + list(t5s[col])
    ax.plot(x, yv, color=c, lw=1.3, marker="o", ms=4, mec=INK2, mew=0.5, path_effects=HALO, zorder=3)
    ax.text(3.1, yv[-1], f"{lab} {yv[-1]:.0f}%", va=va, fontsize=6)
ax.set_xticks(x); ax.set_xticklabels(["0.5\n(native)", "5", "10\n(WorldCover)", "30\n(NLCD)"]); ax.set_xlim(-0.2, 3.85); ax.set_ylim(0, 115)
ax.set_xlabel("Size of the block labelled by its dominant class (m)"); ax.set_ylabel("Area retained in the class (% of native map)")
save(fig, "figE_scale_effect")

# Fig F: HOLC gradients by product
STY = {"ours": dict(color=C_OURS, ls="-", marker="o", mfc=C_OURS, label="This study (0.6 m)"),
       "ours30": dict(color=C_OURS, ls=(0, (3, 2)), marker="o", mfc="white", label="This study relabelled by dominant class at 30 m"),
       "nlcd": dict(color=C_NLCD, ls="-", marker="s", mfc=C_NLCD, label="NLCD (30 m): tree canopy cover in a, vegetation classes in d"),
       "wc": dict(color=C_WC, ls="-", marker="^", mfc=C_WC, label="ESA WorldCover (10 m)")}
panels = [("Tree", [("ours_tree", "ours"), ("ours30_tree", "ours30"), ("nlcd_tcc", "nlcd"), ("wc_tree", "wc")]),
          ("Shrub", [("ours_shrub", "ours"), ("ours30_shrub", "ours30"), ("wc_shrub", "wc")]),
          ("Grass", [("ours_grass", "ours"), ("ours30_grass", "ours30"), ("wc_grass", "wc")]),
          ("All vegetation", [("ours_veg", "ours"), ("nlcd_class_veg", "nlcd"), ("wc_veg", "wc")])]
fig, ax = plt.subplots(1, 4, figsize=(W2, 66 * MM))
for axx, (ttl, series), lt in zip(ax, panels, "abcd"):
    for k, sk in series:
        st = STY[sk]; w = pv[k]; m = w[list("ABCD")].mean(); se = w[list("ABCD")].sem() * 1.96
        axx.fill_between(range(4), m - se, m + se, color=st["color"], alpha=0.18, lw=0)
        axx.plot(range(4), m, color=st["color"], ls=st["ls"], lw=1.1, marker=st["marker"], ms=3.5, mfc=st["mfc"], mec=st["color"], mew=0.8)
    axx.set_xticks(range(4)); axx.set_xticklabels(list("ABCD")); axx.set_xlabel("HOLC grade"); axx.set_xlim(-0.25, 3.25)
    axx.set_ylim(bottom=0); tag(axx, lt, ttl, off=-16)
ax[0].set_ylabel("Mean cover within grade (%)")
fig.legend(handles=[Line2D([], [], color=v["color"], ls=v["ls"], lw=1.1, marker=v["marker"], ms=3.5, mfc=v["mfc"], mec=v["color"], mew=0.8, label=v["label"]) for v in STY.values()],
           loc="outside upper center", ncol=2, handlelength=2.6)
save(fig, "figF_holc_gradient_by_product")

# Fig G: city-level tree cover, this study vs NLCD TCC; and share outside NLCD vegetation classes
fig, ax = plt.subplots(1, 2, figsize=(W2, 76 * MM))
ax[0].scatter(ct_ours, ct_tcc, s=11, color=C_TREE, **EDGE)
mx = max(ct_ours.max(), ct_tcc.max()) * 1.05
ax[0].plot([0, mx], [0, mx], color="black", lw=0.6, ls=(0, (4, 3))); ax[0].set_xlim(0, mx); ax[0].set_ylim(0, mx); ax[0].set_aspect("equal")
ax[0].set_xlabel("City-core tree cover, this study (%)"); ax[0].set_ylabel("City-core tree cover, NLCD tree canopy (%)")
tag(ax[0], "a", f"n = {len(d)} cities, r = {H['city_tree_cover_r']:.2f}", off=-20)
ax[1].hist(city_out, bins=np.arange(0, 101, 4), color=GRADE["B"], **EDGE)
ax[1].axvline(H["veg_outside_nat_pct_match"], color="black", lw=0.6, ls=(0, (4, 3)))
ax[1].annotate(f"All cities pooled: {H['veg_outside_nat_pct_match']:.1f}%", (H["veg_outside_nat_pct_match"], ax[1].get_ylim()[1] * 0.95),
               xytext=(-4, 0), textcoords="offset points", ha="right", va="top", fontsize=6)
ax[1].set_xlabel("Mapped vegetation outside NLCD forest, shrub/scrub\nand grassland pixels (%)"); ax[1].set_ylabel("Number of cities"); ax[1].set_xlim(0, 100)
tag(ax[1], "b", f"n = {len(d)} cities", off=-20)
save(fig, "figG_city_level")

# Fig H: independent 1-m reference (EnviroAtlas MULC)
if len(mul):
    fig, ax = plt.subplots(1, 4, figsize=(W2, 50 * MM))
    for axx, nm, lab, c, lt in ((ax[0], "veg", "All vegetation", GRADE["B"], "a"), (ax[1], "woody", "Tree + shrub", C_TREE, "b"), (ax[2], "grass", "Grass / herbaceous", C_GRASS, "c")):
        xo, yo = f"ours_{nm}_pct", f"mulc_{nm}_pct"
        axx.scatter(mul[xo], mul[yo], s=11, color=c, **EDGE)
        mx = max(mul[xo].max(), mul[yo].max()) * 1.08
        axx.plot([0, mx], [0, mx], color="black", lw=0.6, ls=(0, (4, 3))); axx.set_xlim(0, mx); axx.set_ylim(0, mx); axx.set_aspect("equal")
        axx.set_xlabel("Cover, this study (%)"); axx.set_ylabel("Cover, EnviroAtlas 1 m (%)")
        tag(axx, lt, f"{lab}, r = {np.corrcoef(mul[xo], mul[yo])[0, 1]:.2f}", off=-18)
    cm = conf_all[:, :4] / conf_all[:, :4].sum(0, keepdims=True) * 100
    ax[3].imshow(cm, cmap=SEQ_G, vmin=0, vmax=100)
    nm = ["Not veg.", "Tree", "Shrub", "Grass"]
    ax[3].set_xticks(range(4)); ax[3].set_xticklabels(nm); ax[3].set_yticks(range(4)); ax[3].set_yticklabels(nm)
    ax[3].set_xlabel("EnviroAtlas 1-m class"); ax[3].set_ylabel("This study")
    for i in range(4):
        for j in range(4):
            ax[3].text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=6, color="white" if cm[i, j] > 60 else "black")
    tag(ax[3], "d", "% of each EnviroAtlas class", off=-18)
    for sp in ax[3].spines.values(): sp.set_visible(False)
    ax[3].tick_params(length=0)
    save(fig, "figH_enviroatlas_reference")
# Fig H3: the three cover panels only
if len(mul):
    fig, ax = plt.subplots(1, 3, figsize=(W2 * 0.8, 52 * MM))
    for axx, nm, lab, c, lt in ((ax[0], "veg", "All vegetation", GRADE["B"], "a"), (ax[1], "woody", "Tree + shrub", C_TREE, "b"), (ax[2], "grass", "Grass / herbaceous", C_GRASS, "c")):
        xo, yo = f"ours_{nm}_pct", f"mulc_{nm}_pct"
        axx.scatter(mul[xo], mul[yo], s=11, color=c, **EDGE)
        mx = max(mul[xo].max(), mul[yo].max()) * 1.08
        axx.plot([0, mx], [0, mx], color="black", lw=0.6, ls=(0, (4, 3))); axx.set_xlim(0, mx); axx.set_ylim(0, mx); axx.set_aspect("equal")
        axx.set_xlabel("Cover, this study (%)"); axx.set_ylabel("Cover, EnviroAtlas 1 m (%)")
        tag(axx, lt, f"{lab}, r = {np.corrcoef(mul[xo], mul[yo])[0, 1]:.2f}", off=-18)
    save(fig, "figH3_enviroatlas_cover")
print(json.dumps({k: v for k, v in H.items() if not isinstance(v, dict)}, indent=1, default=float)[:1500])
print("font", FONT)
