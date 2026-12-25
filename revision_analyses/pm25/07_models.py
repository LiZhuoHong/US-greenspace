"""All model fits for one city (Supplementary Note 8).   Usage: python 07_models.py <city> [<city> ...]
Response: PM2.5 of the 1-km cells (the August 2022 file used in the submitted analysis, scale factor 0.1 applied, ug/m3); other periods of
the product as additional responses. Models (GP = the spatial term of Eq. 10):
  A  GP only                     B  vegetation only (no GP)        C  GP + vegetation (the submitted model)
  D  GP + covariates             E  GP + vegetation + covariates    F  vegetation + covariates (no GP)
  G_<group>  GP + vegetation + one group of covariates
  S  GP + vegetation with the spatial trend removed from the vegetation predictors (Spatial+, Dupont et al. 2022)
  C3 / E3    as C / E with the eight types merged into trees, shrubs and grass
Output: out/models/<city>_fits.csv (one row per fit), <city>_betas.csv (coefficients), <city>_cov.csv (covariate coefficients of E)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config
import sys, os, time, warnings, numpy as np, pandas as pd
from scipy.signal import fftconvolve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from pm_model import Model, block_cv
warnings.filterwarnings('ignore')
B = config.WORK; os.makedirs(B + 'out/models', exist_ok=True)
T8 = ['EBF', 'DBF', 'ENF', 'DNF', 'MF', 'ES', 'DS', 'Grass']; G3 = {'tree': T8[:5], 'shrub': T8[5:7], 'grass': T8[7:]}
COV = {'traffic': ['hwy_km_5x5', 'art_km', 'loc_km', 'ldist_hwy'],
       'industry': ['osm_industrial_5x5', 'bld_ind_cover', 'rail_km_5x5', 'ltri_air', 'tri_n_2km'],
       'built': ['bld_cover', 'lidar_bld_volume', 'nlcd_imperv', 'lntl', 'poi_km2'],
       'people': ['pop_km2', 'income', 'education'],
       'physical': ['elev', 'met_tmax', 'met_wind', 'met_rhmin', 'up_hwy', 'up_ind']}
ALLC = [c for g in COV.values() for c in g]
ALT = os.environ.get('PM_ALT') == '1'; SUF = '_alt' if ALT else ''      # PM_ALT=1: only the other periods and the newer version of the product

def load(city):
    C = pd.read_parquet(B + 'out/cells.parquet'); d = C[C.city == city].copy()
    for f in ('cells_met_ghap', 'cells_elev', 'cells_tri'):
        x = pd.read_parquet(B + f'out/{f}.parquet'); d = d.merge(x[x.city == city], on=['city', 'row', 'col'], how='left')
    cv = pd.read_parquet(B + f'out/cov/{city}.parquet'); d = d.merge(cv.drop(columns=[c for c in ('city',) if c in cv]), on=['row', 'col'], how='left')
    d['ldist_hwy'] = np.log1p(d.dist_hwy_km); d['ltri_air'] = np.log1p(d.tri_air_3km); d['lntl'] = np.log1p(d.ntl)
    d['ghap_v2_2022jja'] = d[['ghap_v2_202206', 'ghap_v2_202207', 'ghap_v2_202208']].mean(axis=1, skipna=False)
    # sources upwind of each cell: densities within 6 km weighted by exp(-distance / 3 km) and by the cosine of the angle to the mean wind of August 2022
    u, v = np.nanmean(d.met_u), np.nanmean(d.met_v); r0, c0 = d.row.min(), d.col.min(); nr, nc = d.row.max() - r0 + 1, d.col.max() - c0 + 1
    dy = 1.112; dx = 1.112 * np.cos(np.deg2rad(d.lat.mean())); n = 6; jj, ii = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1))      # ii: row offset of the source (south +), jj: col offset (east +)
    ex, ny = -jj * dx, ii * dy                                                                                                           # vector from the source to the cell (east, north)
    dist = np.hypot(ex, ny); ws = np.hypot(u, v)
    if np.isfinite(ws) and ws > 0:
        cosang = np.where(dist > 0, (ex * u + ny * v) / (np.maximum(dist, 1e-9) * ws), 0.0); K = np.where((dist > 0) & (dist <= 6), np.exp(-dist / 3.0) * np.clip(cosang, 0, None), 0.0)
        for nm, src in (('up_hwy', 'hwy_km'), ('up_ind', 'osm_industrial')):
            g = np.zeros((nr, nc)); g[d.row - r0, d.col - c0] = d[src].fillna(0).values; cz = fftconvolve(g, K[::-1, ::-1], mode='same'); d[nm] = cz[d.row - r0, d.col - c0]   # out[i] = sum_j g[i + offset] K[offset]
    else: d['up_hwy'] = 0.0; d['up_ind'] = 0.0
    return d

def prep(d, cols):
    X = d[cols].astype(float).copy(); X = X.loc[:, X.notna().any()]; X = X.fillna(X.median()); X = X.loc[:, X.std(ddof=1) > 1e-12]; return X

def run(city):
    t0 = time.time(); d0 = load(city); d0 = d0[(d0.pm25_raw >= 1) & (d0.pm25_raw <= 1000)].reset_index(drop=True)
    small = len(d0) < 50                 # cities with fewer than 50 cells: only the models without covariates (23 additional coefficients cannot be estimated)
    if len(d0) < 8: print(city, 'fewer than 8 cells'); return
    for g, tt in G3.items(): d0['km2_' + g] = d0[['km2_' + t for t in tt]].sum(1)
    fits, betas, covs = [], [], []
    def fit(tag, resp, d, veg, cov, gp, cv=False, loo=True, resid_veg=False):
        y = d[resp].values; V = prep(d, veg) if veg else pd.DataFrame(index=d.index); Cc = prep(d, cov) if cov else pd.DataFrame(index=d.index); co = d[['row', 'col']].values
        m0 = Model(y, np.zeros((len(y), 0)), co) if resid_veg else None
        if resid_veg:                                              # Spatial+: remove the part of each vegetation predictor explained by the spatial basis
            P = np.column_stack([np.ones(len(y)), m0.Phi]); V = pd.DataFrame(V.values - P @ np.linalg.lstsq(P, V.values, rcond=None)[0], columns=V.columns, index=V.index)
        Z = np.column_stack([V.values, Cc.values]) if (V.shape[1] + Cc.shape[1]) else np.zeros((len(y), 0)); nv = V.shape[1]
        m = Model(y, Z, co if gp else None).sample().coef_draws(2000); s = m.summary(); c = m.coef
        fv = c[:, 1:1 + nv] @ m.Z[:, :nv].T; fc = c[:, 1 + nv:1 + m.p] @ m.Z[:, nv:].T; s.update(var_veg=float(np.median(fv.var(1, ddof=1))) if nv else 0.0, var_cov=float(np.median(fc.var(1, ddof=1))) if m.p > nv else 0.0)
        if loo: s['loo_r2'] = m.loo()[0]
        if cv:
            pred, fold = block_cv(y, Z, co, gp=gp, start=np.median(m.theta_d, 0)); ok = np.isfinite(pred); s['cv_r2'] = 1 - ((y[ok] - pred[ok]) ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum(); s['cv_rmse'] = float(np.sqrt(((y[ok] - pred[ok]) ** 2).mean()))
            fm = pd.Series(y).groupby(fold).transform('mean').values; s['cv_r2_within'] = 1 - ((y[ok] - pred[ok]) ** 2).sum() / ((y[ok] - fm[ok]) ** 2).sum()
        s.update(city=city, resp=resp, model=tag, n_veg=nv, n_cov=m.p - nv, y_mean=float(y.mean()), y_sd=float(y.std(ddof=1)), y_min=float(y.min()), y_max=float(y.max())); fits.append(s)
        b = c[:, 1:1 + m.p] / m.zsd[None]
        for j, nm in enumerate(list(V.columns) + list(Cc.columns)):
            r = dict(city=city, resp=resp, model=tag, term=nm.replace('km2_', '') if j < nv else nm, beta=np.median(b[:, j]), lo=np.quantile(b[:, j], .025), hi=np.quantile(b[:, j], .975), pneg=(b[:, j] < 0).mean(), sd_x=m.zsd[j], beta_std=np.median(c[:, 1 + j]), lo_std=np.quantile(c[:, 1 + j], .025), hi_std=np.quantile(c[:, 1 + j], .975))
            (betas if j < nv else covs).append(r)
        print(f'  {tag:10s} {resp:16s} n={len(y)} R2={s["r2"]:.3f} loo={s.get("loo_r2", np.nan):.3f} cv={s.get("cv_r2", np.nan):.3f} rhat={s["rhat"]:.3f} [{time.time() - t0:.0f}s]', flush=True)
    v8 = ['km2_' + t for t in T8]; v3 = ['km2_' + g for g in G3]; R = 'pm25'
    if not ALT and small:
        fit('A', R, d0, [], [], True); fit('B', R, d0, v8, [], False); fit('C', R, d0, v8, [], True); fit('S', R, d0, v8, [], True, resid_veg=True); fit('C3', R, d0, v3, [], True); fit('B3', R, d0, v3, [], False, loo=False)
    elif not ALT:
        fit('A', R, d0, [], [], True, cv=True); fit('B', R, d0, v8, [], False, cv=True); fit('C', R, d0, v8, [], True, cv=True)
        fit('D', R, d0, [], ALLC, True, cv=True); fit('E', R, d0, v8, ALLC, True, cv=True); fit('F', R, d0, v8, ALLC, False, cv=True)
        for g, cc in COV.items(): fit('G_' + g, R, d0, v8, cc, True)
        fit('S', R, d0, v8, [], True, resid_veg=True); fit('C3', R, d0, v3, [], True); fit('E3', R, d0, v3, ALLC, True); fit('B3', R, d0, v3, [], False, loo=False); fit('F3', R, d0, v3, ALLC, False, loo=False)
    for resp in (('ghap_v2_202208', 'ghap_v2_2022jja', 'ghap_v2_2022', 'ghap_v2_202108') if ALT else ()):
        d = d0[d0[resp].notna()].reset_index(drop=True)
        if len(d) < 10: continue
        fit('A', resp, d, [], [], True, loo=False); fit('C', resp, d, v8, [], True, loo=False); fit('C3', resp, d, v3, [], True, loo=False)
        if small: continue
        fit('E3', resp, d, v3, ALLC, True, loo=False)
        if resp == 'ghap_v2_202208': fit('E', resp, d, v8, ALLC, True, loo=False); fit('D', resp, d, [], ALLC, True, loo=False)
    pd.DataFrame(fits).to_csv(B + f'out/models/{city}_fits{SUF}.csv', index=False); pd.DataFrame(betas).to_csv(B + f'out/models/{city}_betas{SUF}.csv', index=False); pd.DataFrame(covs).to_csv(B + f'out/models/{city}_cov{SUF}.csv', index=False)
    print(city, 'done %.0fs' % (time.time() - t0), flush=True)

for c in sys.argv[1:]:
    lock = B + f'out/models/{c}{SUF}.lock'
    if os.path.exists(B + f'out/models/{c}_fits{SUF}.csv') or not os.path.exists(B + f'out/cov/{c}.parquet'): continue
    if os.path.exists(lock) and time.time() - os.path.getmtime(lock) < 4 * 3600: continue          # another process is working on this city
    open(lock, 'w').write(str(os.getpid()))
    try: run(c)
    except Exception as e:
        import traceback; print(c, 'ERROR', e); traceback.print_exc()
    if os.path.exists(lock): os.remove(lock)
