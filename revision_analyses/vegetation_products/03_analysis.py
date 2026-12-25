"""Pooled comparison of our map with products built to describe urban vegetation.

Everything is on the 30-m NLCD grid, city cores only.  For each city the script loads our class fractions
(../nlcd_comparison, step 01), NLCD tree canopy cover / impervious / WorldCover (step 02 there), the enhanced urban
tree canopy cover of Corro et al. (2025; nominal 2011), Meta canopy height and GLC_FCS10 (step 01 here) and
Sentinel-2 summer NDVI (step 02 here), and accumulates sufficient statistics.
Outputs: out/tables/*.csv, out/tables/headline.json, out/pooled.npz
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import os, sys, json, glob, warnings
import numpy as np, pandas as pd, rasterio
from affine import Affine
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
warnings.filterwarnings("ignore")
DATA = config.DATA
E15 = config.W15
EXP = config.W24
NLCD_GRID = DATA + "NLCD2024-data/Annual_NLCD_LndCov_2024_CU_C1V1.tif"
ETCC = EXP + "data/enhanced_tcc/EnhancedTCC2011_cbUA2020_COG.tif"
os.makedirs(EXP + "out/tables", exist_ok=True)
with rasterio.open(NLCD_GRID) as n:
    ncrs, nt = n.crs, n.transform
cities = [l.strip() for l in open(os.path.join(_HERE, "cities.txt")) if l.strip()]

# (product key, our key): both in percent of the 30-m pixel (NDVI x100)
PAIRS = [("tcc", "tree"), ("etcc", "tree"), ("meta3", "tree"), ("meta5", "tree"), ("meta1", "woody"), ("glc_tree", "tree"), ("wc_tree", "tree"),
         ("ndvi", "veg"), ("ndvi", "tree"), ("ndvi", "shrub"), ("ndvi", "grass"), ("perv", "veg"),
         ("meta12", "shrub"), ("glc_shrub", "shrub"), ("wc_shrub", "shrub"), ("glc_grass", "grass"), ("wc_grass", "grass"),
         ("tcc", "veg"), ("etcc", "veg"), ("meta3", "veg"), ("glc_veg", "veg"), ("wc_veg", "veg")]
PRODUCTS = ["tree", "shrub", "grass", "veg", "woody", "tcc", "etcc", "meta1", "meta3", "meta5", "meta12", "glc_tree", "glc_shrub", "glc_grass", "glc_veg",
            "wc_tree", "wc_shrub", "wc_grass", "wc_veg", "ndvi", "perv"]
HB = 51                                            # 2-% bins for density plots
DENS = [("tcc", "tree"), ("etcc", "tree"), ("meta3", "tree"), ("ndvi", "veg"), ("ndvi", "tree"), ("glc_tree", "tree")]
NB = 24                                            # NDVI bins of 0.05 from -0.2 to 1.0


def stats6(x, y):
    return np.array([x.size, x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()], np.float64)


def from6(s):
    n, sx, sy, sxx, syy, sxy = s
    if n < 3: return dict(n=int(n), r=np.nan, rmse=np.nan, mean_x=np.nan, mean_y=np.nan, slope=np.nan)
    vx, vy, cxy = sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2, sxy / n - sx * sy / n ** 2
    r = cxy / np.sqrt(vx * vy) if vx > 0 and vy > 0 else np.nan
    return dict(n=int(n), r=float(r), rmse=float(np.sqrt(max((sxx - 2 * sxy + syy) / n, 0))), mean_x=float(sx / n), mean_y=float(sy / n),
                slope=float(cxy / vx) if vx > 0 else np.nan)


pool = {p: np.zeros(6) for p in PAIRS}
dens = {p: np.zeros((HB, HB), np.int64) for p in DENS}
ndvi_comp = np.zeros((NB, 6), np.float64)            # per NDVI bin: n, tree, shrub, grass, veg, veg^2
ndvi_share = np.zeros((NB, 21), np.int64)            # NDVI bin x tree share of vegetation (pixels with >= 20 % vegetation)
ndvi_pure = np.zeros((4, 120), np.int64)             # NDVI histogram (0.01 bins, -0.2..1.0) of pixels >= 80 % tree / shrub / grass, and <= 2 % vegetation
XtX = np.zeros((4, 4)); Xty = np.zeros(4); yy = 0.0; ny = 0
comp_by = {k: np.zeros((11, 5), np.float64) for k in ("tcc", "etcc", "meta3", "ndvi10")}   # per decile-wide bin of the product: n, tree, shrub, grass, non
xt_meta = np.zeros((61, 9), np.int64); xt_glc = np.zeros((256, 9), np.int64)
rows, grows = [], []
for ci, city in enumerate(cities):
    a = np.load(E15 + f"out/agg/{city}.npz"); b = np.load(E15 + f"out/anc/{city}.npz")
    core = b["core"] == 1; nr, nc = core.shape; row0, col0 = int(b["row0"]), int(b["col0"])
    cls = a["cls"].astype(np.float32) / 36.0                                  # percent of pixel
    L = dict(tree=cls[:5].sum(0), shrub=cls[5:7].sum(0), grass=cls[7])
    L["veg"] = L["tree"] + L["shrub"] + L["grass"]; L["woody"] = L["tree"] + L["shrub"]
    ok = {k: core for k in L}
    tcc = b["tcc_match"].astype(np.float32); L["tcc"] = tcc; ok["tcc"] = core & (b["tcc_match"] <= 100)
    imp = b["imp_match"].astype(np.float32); L["perv"] = 100 - imp; ok["perv"] = core & (b["imp_match"] <= 100) & (b["lc_match"] != 11)
    wc = b["wc_counts"].astype(np.float32); wcl = list(b["wc_classes"]); wn = wc.sum(0)
    for nm, cs in (("wc_tree", [10]), ("wc_shrub", [20]), ("wc_grass", [30]), ("wc_veg", [10, 20, 30])):
        L[nm] = 100 * sum(wc[wcl.index(c)] for c in cs) / np.maximum(wn, 1); ok[nm] = core & (wn >= 9)
    # enhanced urban tree canopy cover, 2011 (bilinear from its own 30-m grid)
    t30 = Affine(30, 0, nt.c + col0 * 30, 0, -30, nt.f - row0 * 30)
    with rasterio.open(ETCC) as s, WarpedVRT(s, crs=ncrs, transform=t30, width=nc, height=nr, resampling=Resampling.bilinear) as v:
        e = v.read(1)
    L["etcc"] = e.astype(np.float32); ok["etcc"] = core & (e <= 100)
    tf = EXP + f"out/tiles/{city}.npz"
    if os.path.exists(tf):
        t = np.load(tf); m = t["meta"].astype(np.float32); g = t["glc"].astype(np.float32); cm = np.maximum(m[0], 1); cg = np.maximum(g[0], 1)
        full_m = core & (m[0] >= 0.99 * 900); full_g = core & (g[0] >= 0.99 * 900)
        for nm, v_ in (("meta1", m[1]), ("meta3", m[2]), ("meta5", m[3]), ("meta12", m[1] - m[2])):
            L[nm] = 100 * v_ / cm; ok[nm] = full_m
        for nm, v_ in (("glc_tree", g[1]), ("glc_shrub", g[2]), ("glc_grass", g[3]), ("glc_veg", g[1] + g[2] + g[3])):
            L[nm] = 100 * v_ / cg; ok[nm] = full_g
        xt_meta += t["xt_meta"]; xt_glc += t["xt_glc"]
    sf = EXP + f"out/s2/{city}.npz"
    if os.path.exists(sf):
        s2 = np.load(sf); nd = s2["ndvi"]; L["ndvi"] = 100 * nd; ok["ndvi"] = core & np.isfinite(nd) & (s2["n_valid10"] >= 7) & (b["lc_match"] != 11)
    row = dict(city=city, naip_year=int(b["naip_year"]), core_px=int(core.sum()))
    for p in PRODUCTS:
        row["mean_" + p] = float(L[p][ok[p]].mean()) if p in L and ok[p].any() else np.nan
        row["cover_" + p] = float(ok[p].sum() / core.sum()) if p in L else 0.0
    for (px, py) in PAIRS:
        if px not in L: continue
        m_ = ok[px] & ok[py]
        if m_.sum() < 100: continue
        s6 = stats6(L[px][m_].astype(np.float64), L[py][m_].astype(np.float64)); pool[(px, py)] += s6
        row[f"r_{px}__{py}"] = from6(s6)["r"]
        if (px, py) in dens:
            ix = np.clip((L[px][m_] / 2).astype(int), 0, HB - 1); iy = np.clip((L[py][m_] / 2).astype(int), 0, HB - 1)
            dens[(px, py)] += np.bincount(ix * HB + iy, minlength=HB * HB).reshape(HB, HB)
    for key, px in (("tcc", "tcc"), ("etcc", "etcc"), ("meta3", "meta3")):
        if px not in L: continue
        m_ = ok[px]; bi = np.clip((L[px][m_] / 10).astype(int), 0, 10)
        for j, v_ in enumerate((np.ones(m_.sum()), L["tree"][m_], L["shrub"][m_], L["grass"][m_], 100 - L["veg"][m_])):
            comp_by[key][:, j] += np.bincount(bi, weights=v_, minlength=11)
    if "ndvi" in L:
        m_ = ok["ndvi"]; nd = L["ndvi"][m_] / 100; tr, sh, gr, vg = (L[k][m_].astype(np.float64) for k in ("tree", "shrub", "grass", "veg"))
        bi = np.clip(((nd + 0.2) / 0.05).astype(int), 0, NB - 1)
        for j, v_ in enumerate((np.ones(nd.size), tr, sh, gr, vg, vg * vg)):
            ndvi_comp[:, j] += np.bincount(bi, weights=v_, minlength=NB)
        vv = vg >= 20
        ndvi_share += np.bincount(bi[vv] * 21 + np.clip((20 * tr[vv] / vg[vv]).astype(int), 0, 20), minlength=NB * 21).reshape(NB, 21)
        hb = np.clip(((nd + 0.2) / 0.01).astype(int), 0, 119)
        for j, sel in enumerate((tr >= 80, sh >= 80, gr >= 80, vg <= 2)):
            ndvi_pure[j] += np.bincount(hb[sel], minlength=120)
        Xm = np.stack([np.ones(nd.size), tr, sh, gr], 1); XtX += Xm.T @ Xm; Xty += Xm.T @ nd; yy += float((nd * nd).sum()); ny += nd.size
    rows.append(row)
    # HOLC grade means of every layer
    gr_ = b["grade"]
    for gi, gn in enumerate("ABCD", 1):
        rr = dict(city=city, grade=gn, n_px=int(((gr_ == gi) & core).sum()))
        for p in PRODUCTS:
            if p in L:
                m_ = (gr_ == gi) & ok[p]
                rr[p] = float(L[p][m_].mean()) if m_.sum() >= 20 else np.nan     # same rule as in ../nlcd_comparison
        grows.append(rr)
    if ci % 20 == 0: print(ci, city, flush=True)

d = pd.DataFrame(rows); d.to_csv(EXP + "out/tables/city_summary.csv", index=False)
g = pd.DataFrame(grows); g.to_csv(EXP + "out/tables/city_grade_means.csv", index=False)
# table: agreement of each product with our map
out = []
for (px, py) in PAIRS:
    f = from6(pool[(px, py)]); col = f"r_{px}__{py}"
    cr = d[col].dropna() if col in d else pd.Series(dtype=float)
    cm_ = d[["mean_" + px, "mean_" + py]].dropna()
    out.append(dict(product=px, ours=py, n_pixels=f["n"], mean_product=f["mean_x"], mean_ours=f["mean_y"], r_pixel=f["r"], r2_pixel=f["r"] ** 2 if f["r"] == f["r"] else np.nan,
                    rmse=f["rmse"], slope_ours_on_product=f["slope"], city_r_median=float(cr.median()) if len(cr) else np.nan,
                    city_r_q25=float(cr.quantile(.25)) if len(cr) else np.nan, city_r_q75=float(cr.quantile(.75)) if len(cr) else np.nan, n_cities=int(len(cr)),
                    r_across_cities=float(np.corrcoef(cm_.iloc[:, 0], cm_.iloc[:, 1])[0, 1]) if len(cm_) > 5 else np.nan))
T = pd.DataFrame(out); T.to_csv(EXP + "out/tables/table_agreement.csv", index=False)
# HOLC gradient per product, as in ../nlcd_comparison: mean across the cities that have the grade; bootstrap over cities
rng = np.random.default_rng(1); hol = []
for p in PRODUCTS:
    if p not in g: continue
    w = g.pivot(index="city", columns="grade", values=p)[list("ABCD")]
    if w.notna().all(axis=1).sum() < 10: continue
    v = w.values; idx = rng.integers(0, len(v), (2000, len(v)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); bs_ = np.nanmean(v[idx], axis=1)
    rel = bs_[:, 3] / bs_[:, 0]; ad = w[["A", "D"]].dropna()
    hol.append(dict(product=p, n_cities_all4=int(w.notna().all(axis=1).sum()), n_cities_A_and_D=len(ad), **{f"mean_{k}": float(w[k].mean()) for k in "ABCD"},
                    **{f"lo_{k}": float(np.percentile(bs_[:, i], 2.5)) for i, k in enumerate("ABCD")},
                    **{f"hi_{k}": float(np.percentile(bs_[:, i], 97.5)) for i, k in enumerate("ABCD")}, d_over_a=float(w["D"].mean() / w["A"].mean()),
                    d_over_a_lo=float(np.percentile(rel, 2.5)), d_over_a_hi=float(np.percentile(rel, 97.5)), share_cities_A_gt_D=float((ad["A"] > ad["D"]).mean())))
Hh = pd.DataFrame(hol); Hh.to_csv(EXP + "out/tables/table_holc_by_product.csv", index=False)
# NDVI regression on class fractions
H = dict(n_cities=len(d), n_cities_tiles=int(d.cover_meta3.gt(0).sum()), n_cities_s2=int(d.cover_ndvi.gt(0).sum()))
if ny:
    beta = np.linalg.solve(XtX, Xty); sse = yy - beta @ Xty; sst = yy - XtX[0, 0] * (Xty[0] / XtX[0, 0]) ** 2
    H["ndvi_reg"] = dict(n=int(ny), intercept=float(beta[0]), per100_tree=float(100 * beta[1]), per100_shrub=float(100 * beta[2]), per100_grass=float(100 * beta[3]), r2=float(1 - sse / sst))
cn = ["non", "ebt", "dbt", "ent", "dnt", "mixed", "es", "ds", "grass"]
if xt_meta.sum():
    x = xt_meta.astype(float); h0, h12, h3 = x[0], x[1:3].sum(0), x[3:].sum(0); tot = x.sum(0)
    grp = lambda v: dict(tree=float(v[1:6].sum()), shrub=float(v[6:8].sum()), grass=float(v[8]), non=float(v[0]))
    by_h = {k: grp(v) for k, v in (("h0", h0), ("h1_2", h12), ("h3plus", h3))}
    H["meta_xt"] = dict(area_km2={k: {kk: vv / 1e6 for kk, vv in v.items()} for k, v in by_h.items()},
                        of_our_class_pct_by_height={c: {k: 100 * by_h[k][c] / max(sum(by_h[kk][c] for kk in by_h), 1) for k in by_h} for c in ("tree", "shrub", "grass", "non")},
                        of_height_pct_by_our_class={k: {c: 100 * by_h[k][c] / max(sum(by_h[k].values()), 1) for c in by_h[k]} for k in by_h})
if xt_glc.sum():
    x = xt_glc.astype(float); codes = {"tree": [51, 52, 61, 62, 71, 72, 81, 82, 91, 92], "shrub": [120, 121, 122], "grass": [130], "cropland": [10, 11, 12, 20],
                                       "wetland": list(range(180, 188)), "impervious": [190, 191, 192], "water": [210]}
    used = sum(codes.values(), []); codes["other"] = [c for c in range(256) if c not in used]
    G = {k: x[v].sum(0) for k, v in codes.items()}; ours = lambda v: dict(tree=float(v[1:6].sum()), shrub=float(v[6:8].sum()), grass=float(v[8]), non=float(v[0]))
    M = {k: ours(v) for k, v in G.items()}
    our_tot = {c: sum(M[k][c] for k in M) for c in ("tree", "shrub", "grass", "non")}
    H["glc_xt"] = dict(area_km2={k: {c: v / 1e6 for c, v in M[k].items()} for k in M},
                       glc_area_km2={k: float(G[k].sum() / 1e6) for k in G},
                       of_our_class_pct_by_glc={c: {k: 100 * M[k][c] / max(our_tot[c], 1) for k in M} for c in our_tot},
                       of_our_veg_pct_by_glc={k: 100 * (M[k]["tree"] + M[k]["shrub"] + M[k]["grass"]) / max(our_tot["tree"] + our_tot["shrub"] + our_tot["grass"], 1) for k in M},
                       same_group_pct=100 * (M["tree"]["tree"] + M["shrub"]["shrub"] + M["grass"]["grass"]) / max(our_tot["tree"] + our_tot["shrub"] + our_tot["grass"], 1))
    pd.DataFrame(xt_glc, columns=cn).assign(glc_code=range(256)).query("glc_code in @used or glc_code < 0").to_csv(EXP + "out/tables/xt_glc_code_by_our_class_m2.csv", index=False)
pd.DataFrame(xt_meta, columns=cn).assign(height_m=range(61)).to_csv(EXP + "out/tables/xt_meta_height_by_our_class_m2.csv", index=False)
json.dump(H, open(EXP + "out/tables/headline.json", "w"), indent=1)
np.savez_compressed(EXP + "out/pooled.npz", ndvi_comp=ndvi_comp, ndvi_share=ndvi_share, ndvi_pure=ndvi_pure, xt_meta=xt_meta, xt_glc=xt_glc,
                    **{f"dens_{a_}__{b_}": v for (a_, b_), v in dens.items()}, **{f"comp_{k}": v for k, v in comp_by.items()})
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(T.round(3).to_string()); print(Hh.round(2).to_string()); print(json.dumps(H, indent=1)[:3000])
