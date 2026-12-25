"""Combine the 30-m aggregates (step 01) with the comparison layers (step 02).

Writes per-city and pooled tables to out/tables/ and pooled histograms to out/pooled.npz.
All areas are computed on the NLCD Albers equal-area grid (900 m2 per pixel).
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import os, sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
EXP = config.W15
OUT = EXP + "out/tables/"
os.makedirs(OUT, exist_ok=True)
PX = 900.0 / 1e6            # km2 per 30-m pixel
SUBN = 3600.0
SCALES_M = [1, 2, 5, 10, 30]
NAT = [41, 42, 43, 52, 71]                 # NLCD upland natural vegetation (forest, shrub/scrub, grassland)
WIDE = [41, 42, 43, 52, 71, 81, 82, 90, 95]  # plus planted/cultivated and wetlands
DEV = [21, 22, 23, 24]
WC = {10: "tree", 20: "shrub", 30: "grass"}

cities = [l.strip() for l in open(os.path.join(_HERE, "cities.txt"))]
rows, grade_rows = [], []
P = dict(
    lc={t: np.zeros((256, 5)) for t in ("lc_match", "lc_2021", "lc_2024")},   # px, tree, shrub, grass, veg-majority px
    cls8=np.zeros(8),
    hist_veg_by_lc=np.zeros((256, 51)),
    h_tree_tcc=np.zeros((101, 101)), h_veg_perv=np.zeros((101, 101)),
    h_tree_wc=np.zeros((101, 10)),
    scale=np.zeros((256, 5, 3)), scale_veg=np.zeros((256, 5)), ref=np.zeros((256, 3)),
)
missing = []
for city in cities:
    fa, fb = EXP + f"out/agg/{city}.npz", EXP + f"out/anc/{city}.npz"
    if not (os.path.exists(fa) and os.path.exists(fb)):
        missing.append(city); continue
    a, b = np.load(fa), np.load(fb)
    core = b["core"] == 1
    cls = a["cls"][:, core].astype(np.float64)              # 8 x N sub-pixel counts
    tree, shrub, grass = cls[:5].sum(0) / SUBN, cls[5:7].sum(0) / SUBN, cls[7] / SUBN
    veg = tree + shrub + grass
    n = core.sum()
    r = dict(city=city, naip_year=int(b["naip_year"]), core_km2=n * PX,
             tree_km2=tree.sum() * PX, shrub_km2=shrub.sum() * PX, grass_km2=grass.sum() * PX,
             veg_km2=veg.sum() * PX)
    for i, v in enumerate(a["class_values"]):
        r[f"class{int(v)}_km2"] = cls[i].sum() / SUBN * PX
    P["cls8"] += cls.sum(1) / SUBN * PX

    for tag in ("lc_match", "lc_2021", "lc_2024"):
        lc = b[tag][core]
        acc = P["lc"][tag]
        acc[:, 0] += np.bincount(lc, minlength=256)
        for j, f in enumerate((tree, shrub, grass)):
            acc[:, 1 + j] += np.bincount(lc, weights=f, minlength=256)
        acc[:, 4] += np.bincount(lc, weights=(veg >= 0.5), minlength=256)
        nat, wide, dev = np.isin(lc, NAT), np.isin(lc, WIDE), np.isin(lc, DEV)
        s = tag.replace("lc_", "")
        r[f"nlcd_nat_km2_{s}"] = nat.sum() * PX            # categorical area of NLCD natural vegetation
        r[f"nlcd_wide_km2_{s}"] = wide.sum() * PX
        r[f"nlcd_dev_km2_{s}"] = dev.sum() * PX
        r[f"veg_in_nat_km2_{s}"] = veg[nat].sum() * PX     # our vegetation located in those pixels
        r[f"veg_in_wide_km2_{s}"] = veg[wide].sum() * PX
        r[f"veg_in_dev_km2_{s}"] = veg[dev].sum() * PX
        for nm, f in (("tree", tree), ("shrub", shrub), ("grass", grass)):
            r[f"{nm}_in_dev_km2_{s}"] = f[dev].sum() * PX
            r[f"{nm}_in_nat_km2_{s}"] = f[nat].sum() * PX
    lc = b["lc_match"][core]
    vb = np.clip((veg * 50).round().astype(int), 0, 50)
    np.add.at(P["hist_veg_by_lc"], (lc, vb), 1)

    imp = b["imp_match"][core].astype(np.float64)
    okimp = (imp <= 100) & (lc != 11)          # open water is pervious but not land; leave it out
    perv = 100 - imp
    tcc = b["tcc_match"][core].astype(np.float64)
    oktcc = tcc <= 100
    r["imp_mean"] = imp[okimp].mean()
    r["perv_km2"] = perv[okimp].sum() / 100 * PX
    r["tcc_km2"] = tcc[oktcc].sum() / 100 * PX
    r["tcc_valid_share"] = oktcc.mean()
    r["tree_km2_tccvalid"] = tree[oktcc].sum() * PX
    if oktcc.sum() > 100:
        r["r_tree_tcc"] = np.corrcoef(tree[oktcc], tcc[oktcc])[0, 1]
        r["rmse_tree_tcc"] = np.sqrt(np.mean((tree[oktcc] * 100 - tcc[oktcc]) ** 2))
    if okimp.sum() > 100:
        r["r_veg_perv"] = np.corrcoef(veg[okimp], perv[okimp])[0, 1]
        r["rmse_veg_perv"] = np.sqrt(np.mean((veg[okimp] * 100 - perv[okimp]) ** 2))
    tb = np.clip((tree * 100).round().astype(int), 0, 100)
    vb100 = np.clip((veg * 100).round().astype(int), 0, 100)
    np.add.at(P["h_tree_tcc"], (tb[oktcc], tcc[oktcc].astype(int)), 1)
    np.add.at(P["h_veg_perv"], (vb100[okimp], perv[okimp].astype(int)), 1)

    wcc = b["wc_counts"][:, core].astype(np.float64) / 9.0
    wcl = list(b["wc_classes"])
    wct, wcs, wcg = wcc[wcl.index(10)], wcc[wcl.index(20)], wcc[wcl.index(30)]
    wc_other_veg = wcc[wcl.index(40)] + wcc[wcl.index(90)] + wcc[wcl.index(95)] + wcc[wcl.index(100)]
    r["wc_tree_km2"], r["wc_shrub_km2"], r["wc_grass_km2"] = wct.sum() * PX, wcs.sum() * PX, wcg.sum() * PX
    r["wc_otherveg_km2"] = wc_other_veg.sum() * PX
    r["wc_filled"] = wcc.sum(0).mean()
    r["r_tree_wc"] = np.corrcoef(tree, wct)[0, 1] if n > 100 else np.nan
    np.add.at(P["h_tree_wc"], (tb, np.clip((wct * 9).round().astype(int), 0, 9)), 1)

    # what a coarser categorical map would keep (dominant class per block)
    maj = a["maj"][:, :, core].astype(np.float64)       # scale x group x N  (number of blocks)
    vm = a["vegmaj"][:, core].astype(np.float64)
    for si, m in enumerate(SCALES_M):
        blk = (m / 0.5) ** 2 / SUBN                      # fraction of a 30-m pixel per block
        for k, nm in enumerate(("tree", "shrub", "grass")):
            r[f"dom_{nm}_km2_{m}m"] = maj[si, k].sum() * blk * PX
            P["scale"][:, si, k] += np.bincount(lc, weights=maj[si, k] * blk, minlength=256) * PX
        r[f"vegmaj_km2_{m}m"] = vm[si].sum() * blk * PX
        P["scale_veg"][:, si] += np.bincount(lc, weights=vm[si] * blk, minlength=256) * PX
    for k, f in enumerate((tree, shrub, grass)):
        P["ref"][:, k] += np.bincount(lc, weights=f, minlength=256) * PX
    rows.append(r)

    # HOLC grades
    g = b["grade"][core]
    nat = np.isin(lc, NAT).astype(float)
    wide = np.isin(lc, WIDE).astype(float)
    dom30 = a["maj"][4][:, core].astype(float)           # 30-m dominant class of our own map
    for gi, gn in ((1, "A"), (2, "B"), (3, "C"), (4, "D")):
        m = g == gi
        if m.sum() < 20:
            continue
        mt = m & oktcc
        grade_rows.append(dict(
            city=city, grade=gn, km2=m.sum() * PX,
            ours_tree=tree[m].mean() * 100, ours_shrub=shrub[m].mean() * 100,
            ours_grass=grass[m].mean() * 100, ours_veg=veg[m].mean() * 100,
            nlcd_class_veg=nat[m].mean() * 100, nlcd_class_veg_wide=wide[m].mean() * 100,
            nlcd_tcc=tcc[mt].mean() if mt.sum() else np.nan,
            nlcd_pervious=perv[m & okimp].mean() if (m & okimp).sum() else np.nan,
            wc_tree=wct[m].mean() * 100, wc_shrub=wcs[m].mean() * 100, wc_grass=wcg[m].mean() * 100,
            wc_veg=(wct[m] + wcs[m] + wcg[m]).mean() * 100,
            ours30_tree=dom30[0][m].mean() * 100, ours30_shrub=dom30[1][m].mean() * 100,
            ours30_grass=dom30[2][m].mean() * 100))
    print(city, f"{r['veg_km2']:.1f} km2 veg of {r['core_km2']:.1f}", flush=True)

pd.DataFrame(rows).to_csv(OUT + "city_summary.csv", index=False)
pd.DataFrame(grade_rows).to_csv(OUT + "city_grade_summary.csv", index=False)
np.savez_compressed(EXP + "out/pooled.npz", cls8=P["cls8"], hist_veg_by_lc=P["hist_veg_by_lc"],
                    h_tree_tcc=P["h_tree_tcc"], h_veg_perv=P["h_veg_perv"], h_tree_wc=P["h_tree_wc"],
                    scale=P["scale"], scale_veg=P["scale_veg"], ref=P["ref"],
                    lc_match=P["lc"]["lc_match"], lc_2021=P["lc"]["lc_2021"], lc_2024=P["lc"]["lc_2024"])
print("cities done", len(rows), "missing", len(missing), missing[:10])
