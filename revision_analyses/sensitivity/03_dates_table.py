"""Acquisition dates of the NAIP imagery, temporal mismatch and its effect (Supplementary Note 3), and leaf phenology of the
tree classes against the NLCD forest types as a function of acquisition month (Supplementary Note 5).
Everything is on the 30-m grid; each pixel takes the date of the NAIP tile that owns it (see ../vegetation_products, step 01)."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import os, re, glob, json, datetime, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
DATA = config.DATA
E15 = config.W15
E24 = config.W24
EXP = config.WORK
cities = [l.strip() for l in open(os.path.join(_HERE, "cities.txt")) if l.strip()]
YEARS = [2019, 2020, 2021, 2022, 2023]
TCC = {y: np.load(EXP + f"out/tcc_years/{y}.npz") for y in YEARS if os.path.exists(EXP + f"out/tcc_years/{y}.npz")}
CN = ["ebt", "dbt", "ent", "dnt", "mixed", "es", "ds", "grass"]
trows, grows, yrows = [], [], []
phen = np.zeros((13, 3, 5))            # acquisition month x NLCD forest type (41, 42, 43) x our five tree classes: area in 30-m pixel units
phen_city = []
month_px = np.zeros(13); month_veg = np.zeros((13, 3))
for ci, city in enumerate(cities):
    a = np.load(E15 + f"out/agg/{city}.npz"); b = np.load(E15 + f"out/anc/{city}.npz"); t = np.load(E24 + f"out/tiles/{city}.npz")
    core = b["core"] == 1; cls = a["cls"].astype(np.float32) / 3600.0; grade = b["grade"]; lc = b["lc_match"]
    tiles = sorted(glob.glob(DATA + f"Redlining_city_tile/{city}/Meta_060m/*_meta.tif"))
    dates = [datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3))) for m in (re.search(r"_(20\d\d)(\d\d)(\d\d)", os.path.basename(f)) for f in tiles)]
    owner = t["owner"].astype(int); used = np.unique(owner[core & (owner >= 0)])
    mon_t = np.array([d.month for d in dates]); yr_t = np.array([d.year for d in dates]); doy_t = np.array([d.timetuple().tm_yday for d in dates])
    mon = np.where(owner >= 0, mon_t[np.clip(owner, 0, None)], 0); yr = np.where(owner >= 0, yr_t[np.clip(owner, 0, None)], 0)
    area = np.bincount(owner[core & (owner >= 0)], minlength=len(tiles)).astype(float); w = area / area.sum()
    ud = [dates[k] for k in used]
    yshare = {y: float(w[yr_t == y].sum()) for y in sorted(set(yr_t[used]))}
    trows.append(dict(city=city, n_tiles=len(used), first_date=min(ud).isoformat(), last_date=max(ud).isoformat(), main_year=int(max(yshare, key=yshare.get)), year_shares=json.dumps({int(k): round(v, 3) for k, v in yshare.items()}),
                      n_dates=len(set(ud)), share_jun_aug=float(w[np.isin(mon_t, [6, 7, 8])].sum()), share_may_sep=float(w[np.isin(mon_t, [5, 6, 7, 8, 9])].sum()),
                      share_oct=float(w[mon_t == 10].sum()), share_nov_apr=float(w[np.isin(mon_t, [11, 12, 1, 2, 3, 4])].sum()), median_doy=float(np.median(np.repeat(doy_t, np.round(area / max(area.sum(), 1) * 1000).astype(int)))) if area.sum() else np.nan,
                      core_km2=float(core.sum() * 9e-4), naip_year_15=int(b["naip_year"])))
    L = dict(tree=cls[:5].sum(0) * 100, shrub=cls[5:7].sum(0) * 100, grass=cls[7] * 100); L["veg"] = L["tree"] + L["shrub"] + L["grass"]
    peak = np.isin(mon, [6, 7, 8]); grow = np.isin(mon, [5, 6, 7, 8, 9])
    for gi, gn in enumerate("ABCD", 1):
        m = core & (grade == gi)
        if m.sum() < 20: continue
        r = dict(city=city, grade=gn, n_px=int(m.sum()), main_year=trows[-1]["main_year"], share_may_sep=trows[-1]["share_may_sep"])
        for k, v in L.items():
            r[k] = float(v[m].mean())
            r[k + "_grow"] = float(v[m & grow].mean()) if (m & grow).sum() >= 20 else np.nan           # pixels imaged May-September only
            r[k + "_peak"] = float(v[m & peak].mean()) if (m & peak).sum() >= 20 else np.nan           # pixels imaged June-August only
        for y, z in TCC.items():
            x = z[city]; mm = m & (x <= 100); r[f"tcc_{y}"] = float(x[mm].mean()) if mm.sum() >= 20 else np.nan
        grows.append(r)
    yr_row = dict(city=city, main_year=trows[-1]["main_year"])
    for y, z in TCC.items():
        x = z[city]; mm = core & (x <= 100); yr_row[f"tcc_{y}"] = float(x[mm].mean())
    if len(TCC) == 5:
        x0, x1 = TCC[2019][city].astype(float), TCC[2023][city].astype(float); mm = core & (x0 <= 100) & (x1 <= 100)
        yr_row["mean_abs_px_change_2019_2023"] = float(np.abs(x1 - x0)[mm].mean()); yr_row["share_px_change_gt10"] = float((np.abs(x1 - x0)[mm] > 10).mean())
    yrows.append(yr_row)
    # leaf phenology of our tree classes inside NLCD forest pixels, by month of the NAIP tile
    pc = dict(city=city)
    for fi, code in enumerate((41, 42, 43)):
        m = core & (lc == code) & (mon > 0)
        if m.any():
            for k in range(5):
                phen[:, fi, k] += np.bincount(mon[m], weights=cls[k][m], minlength=13)
        tr = cls[:5][:, core & (lc == code)].sum(1); pc[f"n_{code}"] = int((core & (lc == code)).sum())
        for k in range(5): pc[f"{code}_{CN[k]}"] = float(tr[k])
    phen_city.append(pc)
    month_px += np.bincount(mon[core], minlength=13)
    for j, k in enumerate(("tree", "shrub", "grass")):
        month_veg[:, j] += np.bincount(mon[core], weights=L[k][core] / 100, minlength=13)
    if ci % 25 == 0: print(ci, city, flush=True)
T = pd.DataFrame(trows); T.to_csv(EXP + "out/tables/city_naip_dates.csv", index=False)
Gd = pd.DataFrame(grows); Gd.to_csv(EXP + "out/tables/dates_city_grade.csv", index=False); Y = pd.DataFrame(yrows); Y.to_csv(EXP + "out/tables/tcc_by_year_city.csv", index=False)
PC = pd.DataFrame(phen_city); PC.to_csv(EXP + "out/tables/phenology_by_city.csv", index=False)
np.savez(EXP + "out/phenology_month.npz", phen=phen, month_px=month_px, month_veg=month_veg)
rng = np.random.default_rng(3)


def grad(df, col):
    w = df.pivot(index="city", columns="grade", values=col).reindex(columns=list("ABCD")); ad = w[["A", "D"]].dropna()
    v = w.values; idx = rng.integers(0, len(v), (2000, len(v))); bs = np.nanmean(v[idx], axis=1); rel = bs[:, 3] / bs[:, 0]
    return dict(n_cities=int(len(w)), n_A_and_D=int(len(ad)), **{f"mean_{g}": float(w[g].mean()) for g in "ABCD"}, d_over_a=float(w["D"].mean() / w["A"].mean()),
                d_over_a_lo=float(np.percentile(rel, 2.5)), d_over_a_hi=float(np.percentile(rel, 97.5)), share_A_gt_D=float((ad.A > ad.D).mean()), a_minus_d=float(w["A"].mean() - w["D"].mean()))


S = []
subsets = {"all cities": Gd, "imagery 2021-2023 only": Gd[Gd.main_year >= 2021], "imagery 2019-2020": Gd[Gd.main_year <= 2020], "imagery 2021": Gd[Gd.main_year == 2021], "imagery 2022": Gd[Gd.main_year == 2022],
           "imagery 2023": Gd[Gd.main_year == 2023], "cities with >=90% of area imaged May-Sep": Gd[Gd.share_may_sep >= 0.9], "cities with <90% imaged May-Sep": Gd[Gd.share_may_sep < 0.9]}
for name, df in subsets.items():
    for c in ("tree", "shrub", "grass", "veg"):
        if df.city.nunique() >= 5: S.append(dict(subset=name, cls=c, **grad(df, c)))
for c in ("tree", "shrub", "grass", "veg"):
    S.append(dict(subset="pixels imaged May-Sep only", cls=c, **grad(Gd, c + "_grow"))); S.append(dict(subset="pixels imaged Jun-Aug only", cls=c, **grad(Gd, c + "_peak")))
for y in TCC: S.append(dict(subset=f"NLCD tree canopy cover {y}", cls="tcc", **grad(Gd, f"tcc_{y}")))
S = pd.DataFrame(S); S.to_csv(EXP + "out/tables/dates_sensitivity.csv", index=False)
H = dict(n_cities=len(T), tiles=int(T.n_tiles.sum()), first=T.first_date.min(), last=T.last_date.max(), main_year_counts={int(k): int(v) for k, v in T.main_year.value_counts().sort_index().items()},
         cities_multi_year=int((T.year_shares.map(lambda s: len(json.loads(s))) > 1).sum()),
         area_share={k: float((T[k] * T.core_km2).sum() / T.core_km2.sum()) for k in ("share_jun_aug", "share_may_sep", "share_oct", "share_nov_apr")},
         cities_ge90_may_sep=int((T.share_may_sep >= 0.9).sum()), cities_lt50_may_sep=int((T.share_may_sep < 0.5).sum()),
         month_area_share={int(m): float(month_px[m] / month_px[1:].sum()) for m in range(1, 13)})
if len(TCC) == 5:
    yc = Y[[f"tcc_{y}" for y in YEARS]]
    H["tcc"] = dict(mean_by_year={y: float(Y[f"tcc_{y}"].mean()) for y in YEARS}, city_abs_change_2019_2023_median=float((Y.tcc_2023 - Y.tcc_2019).abs().median()), city_abs_change_2019_2023_p90=float((Y.tcc_2023 - Y.tcc_2019).abs().quantile(.9)),
                    city_change_mean=float((Y.tcc_2023 - Y.tcc_2019).mean()), mean_abs_px_change=float(Y.mean_abs_px_change_2019_2023.mean()), share_px_change_gt10=float(Y.share_px_change_gt10.mean()),
                    r_city_2019_2023=float(np.corrcoef(Y.tcc_2019, Y.tcc_2023)[0, 1]))
    w19 = Gd.pivot(index="city", columns="grade", values="tcc_2019"); w23 = Gd.pivot(index="city", columns="grade", values="tcc_2023"); dd = pd.concat([(w19.A - w19.D).rename("d19"), (w23.A - w23.D).rename("d23")], axis=1).dropna()
    H["tcc"]["r_AminusD_2019_2023"] = float(np.corrcoef(dd.d19, dd.d23)[0, 1]); H["tcc"]["grade_abs_change_median"] = float(np.nanmedian(np.abs((w23 - w19).values)))
# phenology agreement
ph = phen[1:].sum(0)                              # NLCD type x our tree class
dec = ph[:, [1, 3]].sum(1); evg = ph[:, [0, 2]].sum(1); mix = ph[:, 4]; tot = ph.sum(1)
H["phenology"] = dict(in_nlcd_deciduous=dict(deciduous=float(dec[0] / tot[0]), evergreen=float(evg[0] / tot[0]), mixed=float(mix[0] / tot[0]), tree_km2=float(tot[0] * 9e-4)),
                      in_nlcd_evergreen=dict(deciduous=float(dec[1] / tot[1]), evergreen=float(evg[1] / tot[1]), mixed=float(mix[1] / tot[1]), tree_km2=float(tot[1] * 9e-4)),
                      in_nlcd_mixed=dict(deciduous=float(dec[2] / tot[2]), evergreen=float(evg[2] / tot[2]), mixed=float(mix[2] / tot[2]), tree_km2=float(tot[2] * 9e-4)),
                      class_km2_in_forest={CN[k]: float(ph[:, k].sum() * 9e-4) for k in range(5)},
                      by_month={int(m): dict(dec_in_41=float(phen[m, 0, [1, 3]].sum() / max(phen[m, 0].sum(), 1e-9)), evg_in_42=float(phen[m, 1, [0, 2]].sum() / max(phen[m, 1].sum(), 1e-9)),
                                             km2_41=float(phen[m, 0].sum() * 9e-4), km2_42=float(phen[m, 1].sum() * 9e-4)) for m in range(1, 13)})
json.dump(H, open(EXP + "out/tables/dates_headline.json", "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
print(S.round(3).to_string()); print(json.dumps(H, indent=1))
